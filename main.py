from __future__ import annotations

import argparse
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from PySide6.QtCore import QObject, QRunnable, Qt, QThreadPool, Signal
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (
	QApplication,
	QFileDialog,
	QHBoxLayout,
	QLabel,
	QMainWindow,
	QMessageBox,
	QPushButton,
	QVBoxLayout,
	QWidget,
)
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms


VALID_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
CLASS_TO_IDX = {"no_tumor": 0, "tumor": 1}
IDX_TO_CLASS = {0: "Brak guza", 1: "Guz"}
CLASS_DIR_ALIASES = {
	"no_tumor": ["no_tumor", "no", "negative"],
	"tumor": ["tumor", "yes", "positive"],
}


@dataclass
class TrainConfig:
	csv_path: Path
	model_out: Path
	image_size: int = 224
	batch_size: int = 16
	epochs: int = 8
	lr: float = 1e-4
	seed: int = 42


def set_seed(seed: int) -> None:
	torch.manual_seed(seed)
	np.random.seed(seed)
	if torch.cuda.is_available():
		torch.cuda.manual_seed_all(seed)


def build_index_csv(dataset_root: Path, out_csv: Path, val_ratio: float = 0.15, test_ratio: float = 0.15) -> pd.DataFrame:
	if not dataset_root.exists():
		raise FileNotFoundError(f"Nie znaleziono katalogu datasetu: {dataset_root}")

	rows = []
	for class_name, class_idx in CLASS_TO_IDX.items():
		aliases = CLASS_DIR_ALIASES[class_name]
		for alias in aliases:
			class_dir = dataset_root / alias
			if not class_dir.exists():
				continue

			for root, _, files in os.walk(class_dir):
				for file_name in files:
					ext = Path(file_name).suffix.lower()
					if ext not in VALID_EXTENSIONS:
						continue
					full_path = Path(root) / file_name
					rows.append(
						{
							"path": str(full_path.resolve()),
							"label": class_idx,
							"class_name": class_name,
						}
					)

	if not rows:
		raise ValueError("Brak obrazow. Sprawdz foldery: no_tumor i tumor.")

	df = pd.DataFrame(rows)
	df = df.sample(frac=1.0, random_state=42).reset_index(drop=True)

	n = len(df)
	n_test = int(n * test_ratio)
	n_val = int(n * val_ratio)
	df["split"] = "train"
	if n_test > 0:
		df.loc[: n_test - 1, "split"] = "test"
	if n_val > 0:
		df.loc[n_test : n_test + n_val - 1, "split"] = "val"

	out_csv.parent.mkdir(parents=True, exist_ok=True)
	df.to_csv(out_csv, index=False)
	return df


class MRIDataset(Dataset):
	def __init__(self, df: pd.DataFrame, transform: Optional[Callable] = None):
		self.df = df.reset_index(drop=True)
		self.transform = transform

	def __len__(self) -> int:
		return len(self.df)

	def __getitem__(self, idx: int):
		row = self.df.iloc[idx]
		image = Image.open(row["path"]).convert("RGB")
		if self.transform:
			image = self.transform(image)
		label = int(row["label"])
		return image, label


def build_transforms(image_size: int):
	train_tf = transforms.Compose(
		[
			transforms.Resize((image_size, image_size)),
			transforms.RandomHorizontalFlip(p=0.5),
			transforms.RandomRotation(10),
			transforms.ToTensor(),
			transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
		]
	)
	eval_tf = transforms.Compose(
		[
			transforms.Resize((image_size, image_size)),
			transforms.ToTensor(),
			transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
		]
	)
	return train_tf, eval_tf


def build_model() -> nn.Module:
	model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
	in_features = model.fc.in_features
	model.fc = nn.Linear(in_features, 2)
	return model


def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[float, float]:
	model.eval()
	total = 0
	correct = 0
	running_loss = 0.0
	criterion = nn.CrossEntropyLoss()

	with torch.no_grad():
		for images, labels in loader:
			images = images.to(device)
			labels = labels.to(device)
			logits = model(images)
			loss = criterion(logits, labels)

			preds = torch.argmax(logits, dim=1)
			total += labels.size(0)
			correct += (preds == labels).sum().item()
			running_loss += loss.item() * labels.size(0)

	if total == 0:
		return 0.0, 0.0

	avg_loss = running_loss / total
	acc = correct / total
	return avg_loss, acc


def train(config: TrainConfig) -> None:
	set_seed(config.seed)

	df = pd.read_csv(config.csv_path)
	train_df = df[df["split"] == "train"]
	val_df = df[df["split"] == "val"]
	test_df = df[df["split"] == "test"]

	train_tf, eval_tf = build_transforms(config.image_size)

	train_loader = DataLoader(MRIDataset(train_df, train_tf), batch_size=config.batch_size, shuffle=True, num_workers=0)
	val_loader = DataLoader(MRIDataset(val_df, eval_tf), batch_size=config.batch_size, shuffle=False, num_workers=0)
	test_loader = DataLoader(MRIDataset(test_df, eval_tf), batch_size=config.batch_size, shuffle=False, num_workers=0)

	device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
	model = build_model().to(device)
	optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr)
	criterion = nn.CrossEntropyLoss()

	best_val_acc = -1.0
	config.model_out.parent.mkdir(parents=True, exist_ok=True)

	for epoch in range(config.epochs):
		model.train()
		total = 0
		correct = 0
		running_loss = 0.0

		for images, labels in train_loader:
			images = images.to(device)
			labels = labels.to(device)

			optimizer.zero_grad()
			logits = model(images)
			loss = criterion(logits, labels)
			loss.backward()
			optimizer.step()

			preds = torch.argmax(logits, dim=1)
			total += labels.size(0)
			correct += (preds == labels).sum().item()
			running_loss += loss.item() * labels.size(0)

		train_loss = running_loss / max(total, 1)
		train_acc = correct / max(total, 1)
		val_loss, val_acc = evaluate(model, val_loader, device)

		print(
			f"Epoch {epoch + 1}/{config.epochs} | "
			f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} | "
			f"val_loss={val_loss:.4f} val_acc={val_acc:.4f}"
		)

		if val_acc > best_val_acc:
			best_val_acc = val_acc
			torch.save(model.state_dict(), config.model_out)

	print(f"Zapisano najlepszy model: {config.model_out}")

	# Test with best checkpoint.
	model.load_state_dict(torch.load(config.model_out, map_location=device))
	test_loss, test_acc = evaluate(model, test_loader, device)
	print(f"Test | loss={test_loss:.4f} acc={test_acc:.4f}")


def predict_image(model: nn.Module, image_path: Path, image_size: int, device: torch.device) -> tuple[int, float]:
	_, eval_tf = build_transforms(image_size)
	image = Image.open(image_path).convert("RGB")
	tensor = eval_tf(image).unsqueeze(0).to(device)
	model.eval()
	with torch.no_grad():
		logits = model(tensor)
		probs = torch.softmax(logits, dim=1)
		pred_idx = int(torch.argmax(probs, dim=1).item())
		confidence = float(probs[0, pred_idx].item())
	return pred_idx, confidence


class WorkerSignals(QObject):
	done = Signal(int, float)
	failed = Signal(str)


class PredictWorker(QRunnable):
	def __init__(self, image_path: Path, model_path: Path, image_size: int):
		super().__init__()
		self.image_path = image_path
		self.model_path = model_path
		self.image_size = image_size
		self.signals = WorkerSignals()

	def run(self) -> None:
		try:
			device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
			model = build_model().to(device)
			state_dict = torch.load(self.model_path, map_location=device)
			model.load_state_dict(state_dict)

			pred_idx, confidence = predict_image(model, self.image_path, self.image_size, device)
			self.signals.done.emit(pred_idx, confidence)
		except Exception as exc:  # pragma: no cover
			self.signals.failed.emit(str(exc))


class MainWindow(QMainWindow):
	def __init__(self, model_path: Path, image_size: int = 224):
		super().__init__()
		self.model_path = model_path
		self.image_size = image_size
		self.thread_pool = QThreadPool.globalInstance()
		self.selected_image: Optional[Path] = None

		self.setWindowTitle("MRI Brain Tumor Checker")
		self.resize(780, 520)

		self.image_label = QLabel("Wybierz obraz MRI")
		self.image_label.setAlignment(Qt.AlignCenter)
		self.image_label.setMinimumHeight(340)
		self.image_label.setStyleSheet("border: 1px solid #888; background-color: #f5f5f5;")

		self.result_label = QLabel("Wynik: -")
		self.result_label.setAlignment(Qt.AlignCenter)
		self.result_label.setStyleSheet("font-size: 18px; font-weight: bold;")

		open_btn = QPushButton("Wczytaj obraz")
		open_btn.clicked.connect(self.open_image)

		predict_btn = QPushButton("Analizuj")
		predict_btn.clicked.connect(self.predict)

		button_row = QHBoxLayout()
		button_row.addWidget(open_btn)
		button_row.addWidget(predict_btn)

		root = QVBoxLayout()
		root.addWidget(self.image_label)
		root.addLayout(button_row)
		root.addWidget(self.result_label)

		container = QWidget()
		container.setLayout(root)
		self.setCentralWidget(container)

	def open_image(self) -> None:
		file_path, _ = QFileDialog.getOpenFileName(
			self,
			"Wybierz obraz",
			"",
			"Images (*.png *.jpg *.jpeg *.bmp *.tif *.tiff)",
		)
		if not file_path:
			return

		self.selected_image = Path(file_path)
		pixmap = QPixmap(file_path)
		if pixmap.isNull():
			QMessageBox.warning(self, "Blad", "Nie udalo sie otworzyc obrazu.")
			return

		scaled = pixmap.scaled(self.image_label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
		self.image_label.setPixmap(scaled)
		self.result_label.setText("Wynik: obraz zaladowany, kliknij Analizuj")

	def predict(self) -> None:
		if self.selected_image is None:
			QMessageBox.information(self, "Informacja", "Najpierw wybierz obraz.")
			return
		if not self.model_path.exists():
			QMessageBox.warning(self, "Blad", f"Brak modelu: {self.model_path}")
			return

		self.result_label.setText("Wynik: analiza...")

		worker = PredictWorker(self.selected_image, self.model_path, self.image_size)
		worker.signals.done.connect(self.on_predict_done)
		worker.signals.failed.connect(self.on_predict_failed)
		self.thread_pool.start(worker)

	def on_predict_done(self, pred_idx: int, confidence: float) -> None:
		cls_name = IDX_TO_CLASS[pred_idx]
		self.result_label.setText(f"Wynik: {cls_name} ({confidence * 100:.1f}%)")

	def on_predict_failed(self, error_msg: str) -> None:
		QMessageBox.critical(self, "Blad inferencji", error_msg)
		self.result_label.setText("Wynik: blad")


def run_gui(model_path: Path, image_size: int = 224) -> None:
	app = QApplication(sys.argv)
	window = MainWindow(model_path=model_path, image_size=image_size)
	window.show()
	app.exec()


def parse_args() -> argparse.Namespace:
	parser = argparse.ArgumentParser(description="Binary MRI tumor classifier: train + GUI")
	subparsers = parser.add_subparsers(dest="cmd", required=True)

	prep = subparsers.add_parser("prepare-csv", help="Skanuje dataset i tworzy CSV")
	prep.add_argument("--dataset-root", type=Path, required=True, help="Katalog z no_tumor/ i tumor/")
	prep.add_argument("--out-csv", type=Path, default=Path("data/index.csv"))

	train_cmd = subparsers.add_parser("train", help="Trenuje model binarny")
	train_cmd.add_argument("--csv", type=Path, default=Path("data/index.csv"))
	train_cmd.add_argument("--model-out", type=Path, default=Path("checkpoints/best_model.pth"))
	train_cmd.add_argument("--image-size", type=int, default=224)
	train_cmd.add_argument("--batch-size", type=int, default=16)
	train_cmd.add_argument("--epochs", type=int, default=8)
	train_cmd.add_argument("--lr", type=float, default=1e-4)

	gui = subparsers.add_parser("gui", help="Uruchamia aplikacje okienkowa")
	gui.add_argument("--model", type=Path, default=Path("checkpoints/best_model.pth"))
	gui.add_argument("--image-size", type=int, default=224)

	return parser.parse_args()


def main() -> None:
	args = parse_args()

	if args.cmd == "prepare-csv":
		df = build_index_csv(args.dataset_root, args.out_csv)
		print(df["split"].value_counts())
		print(f"CSV zapisany: {args.out_csv}")
		return

	if args.cmd == "train":
		cfg = TrainConfig(
			csv_path=args.csv,
			model_out=args.model_out,
			image_size=args.image_size,
			batch_size=args.batch_size,
			epochs=args.epochs,
			lr=args.lr,
		)
		train(cfg)
		return

	if args.cmd == "gui":
		run_gui(args.model, image_size=args.image_size)
		return

	raise ValueError(f"Nieznana komenda: {args.cmd}")


if __name__ == "__main__":
	main()
