import gc
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_cosine_schedule_with_warmup,
)

from src.features import build_fold_tfidf_features, get_meta_features


def train_tfidf_logreg(
    train: pd.DataFrame,
    test: pd.DataFrame,
    y: np.ndarray,
    splits: list,
    num_classes: int,
    C: float = 2.0,
):
    train_meta_raw = get_meta_features(train)
    test_meta_raw = get_meta_features(test)

    oof_probs = np.zeros((len(train), num_classes))
    test_probs = np.zeros((len(test), num_classes))
    n_splits = len(splits)

    for fold, (tr_idx, va_idx) in enumerate(splits):
        X_tr, X_va, X_te = build_fold_tfidf_features(
            train["text"], test["text"], train_meta_raw, test_meta_raw, tr_idx, va_idx
        )

        clf = LogisticRegression(C=C, max_iter=1000)
        clf.fit(X_tr, y[tr_idx])

        oof_probs[va_idx] = clf.predict_proba(X_va)
        test_probs += clf.predict_proba(X_te) / n_splits

        fold_score = balanced_accuracy_score(y[va_idx], oof_probs[va_idx].argmax(axis=1))
        print(f"[TF-IDF + LogReg] Fold {fold + 1} Balanced Accuracy: {fold_score:.5f}")

    cv_score = balanced_accuracy_score(y, oof_probs.argmax(axis=1))
    print(f"\n[TF-IDF + LogReg] Overall 5-Fold OOF Balanced Accuracy: {cv_score:.5f}")
    return oof_probs, test_probs


class LLMTextDataset(Dataset):
    def __init__(
        self,
        texts,
        tokenizer,
        labels=None,
        max_len: int = 512,
        head_tokens: int = 384,
        tail_tokens: int = 128,
    ):
        self.texts = list(texts)
        self.tokenizer = tokenizer
        self.labels = labels
        self.max_len = max_len
        self.head_tokens = head_tokens
        self.tail_tokens = tail_tokens

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        ids = self.tokenizer.encode(self.texts[idx], add_special_tokens=False)
        if len(ids) > self.max_len - 2:
            ids = ids[: self.head_tokens] + ids[-self.tail_tokens :]
        input_ids = [self.tokenizer.cls_token_id] + ids + [self.tokenizer.sep_token_id]
        attn_mask = [1] * len(input_ids)

        item = {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attn_mask, dtype=torch.long),
        }
        if self.labels is not None:
            item["labels"] = torch.tensor(self.labels[idx], dtype=torch.long)
        return item


def make_collate_fn(pad_token_id: int):
    def collate_fn(batch):
        max_b = max(len(x["input_ids"]) for x in batch)
        input_ids, attn_mask, labels = [], [], []
        for x in batch:
            pad_len = max_b - len(x["input_ids"])
            input_ids.append(
                torch.cat([x["input_ids"], torch.full((pad_len,), pad_token_id)])
            )
            attn_mask.append(
                torch.cat([x["attention_mask"], torch.zeros(pad_len, dtype=torch.long)])
            )
            if "labels" in x:
                labels.append(x["labels"])
        out = {
            "input_ids": torch.stack(input_ids),
            "attention_mask": torch.stack(attn_mask),
        }
        if labels:
            out["labels"] = torch.stack(labels)
        return out

    return collate_fn


def train_deberta(
    train: pd.DataFrame,
    test: pd.DataFrame,
    y: np.ndarray,
    splits: list,
    num_classes: int,
    model_path: str = "/kaggle/input/deberta-v3-base",
    max_len: int = 512,
    head_tokens: int = 384,
    tail_tokens: int = 128,
    batch_size: int = 8,
    epochs: int = 4,
    lr: float = 2e-5,
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    collate_fn = make_collate_fn(tokenizer.pad_token_id)

    oof_probs_bert = np.zeros((len(train), num_classes))
    test_probs_bert = np.zeros((len(test), num_classes))
    n_splits = len(splits)

    test_ds = LLMTextDataset(
        test["text"], tokenizer, max_len=max_len, head_tokens=head_tokens, tail_tokens=tail_tokens
    )
    test_loader = DataLoader(test_ds, batch_size=batch_size * 2, shuffle=False, collate_fn=collate_fn)

    for fold, (tr_idx, va_idx) in enumerate(splits):
        print(f"\n========== [DeBERTa] Fold {fold + 1} / {n_splits} ==========")
        tr_ds = LLMTextDataset(
            train["text"].iloc[tr_idx], tokenizer, y[tr_idx], max_len, head_tokens, tail_tokens
        )
        va_ds = LLMTextDataset(
            train["text"].iloc[va_idx], tokenizer, y[va_idx], max_len, head_tokens, tail_tokens
        )

        tr_loader = DataLoader(tr_ds, batch_size=batch_size, shuffle=True, collate_fn=collate_fn)
        va_loader = DataLoader(va_ds, batch_size=batch_size * 2, shuffle=False, collate_fn=collate_fn)

        model = AutoModelForSequenceClassification.from_pretrained(
            model_path, num_labels=num_classes, torch_dtype=torch.float32
        )
        model.to(device)

        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
        total_steps = len(tr_loader) * epochs
        scheduler = get_cosine_schedule_with_warmup(
            optimizer,
            num_warmup_steps=int(0.1 * total_steps),
            num_training_steps=total_steps,
        )
        criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
        scaler = torch.amp.GradScaler("cuda")

        best_va_score = -1.0
        best_va_probs = None

        for epoch in range(epochs):
            model.train()
            tr_loss = 0.0
            for batch in tr_loader:
                optimizer.zero_grad()
                input_ids = batch["input_ids"].to(device)
                attn_mask = batch["attention_mask"].to(device)
                labels = batch["labels"].to(device)

                with torch.amp.autocast("cuda"):
                    outputs = model(input_ids=input_ids, attention_mask=attn_mask)
                    loss = criterion(outputs.logits, labels)

                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                tr_loss += loss.item()

            model.eval()
            va_preds = []
            with torch.no_grad():
                for batch in va_loader:
                    input_ids = batch["input_ids"].to(device)
                    attn_mask = batch["attention_mask"].to(device)
                    with torch.amp.autocast("cuda"):
                        logits = model(input_ids=input_ids, attention_mask=attn_mask).logits
                        probs = torch.softmax(logits, dim=-1).cpu().numpy()
                    va_preds.append(probs)

            va_probs = np.vstack(va_preds)
            va_score = balanced_accuracy_score(y[va_idx], va_probs.argmax(axis=1))
            print(
                f"Epoch {epoch + 1} | Train Loss: {tr_loss / len(tr_loader):.4f} | "
                f"Val Balanced Acc: {va_score:.5f}"
            )

            if va_score > best_va_score:
                best_va_score = va_score
                best_va_probs = va_probs
                torch.save(model.state_dict(), f"deberta_fold{fold}.pt")

        oof_probs_bert[va_idx] = best_va_probs

        model.load_state_dict(torch.load(f"deberta_fold{fold}.pt"))
        model.eval()
        fold_test_preds = []
        with torch.no_grad():
            for batch in test_loader:
                input_ids = batch["input_ids"].to(device)
                attn_mask = batch["attention_mask"].to(device)
                with torch.amp.autocast("cuda"):
                    logits = model(input_ids=input_ids, attention_mask=attn_mask).logits
                    probs = torch.softmax(logits, dim=-1).cpu().numpy()
                fold_test_preds.append(probs)
        test_probs_bert += np.vstack(fold_test_preds) / n_splits

        del model, optimizer, scheduler
        gc.collect()
        torch.cuda.empty_cache()

    bert_cv = balanced_accuracy_score(y, oof_probs_bert.argmax(axis=1))
    print(f"\n[DeBERTa] Overall 5-Fold OOF Balanced Accuracy: {bert_cv:.5f}")
    return oof_probs_bert, test_probs_bert
