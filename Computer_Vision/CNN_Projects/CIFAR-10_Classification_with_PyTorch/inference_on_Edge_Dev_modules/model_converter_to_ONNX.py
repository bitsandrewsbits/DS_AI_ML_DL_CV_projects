# model converter to ONNX format for Nvidia Jetson Nano(2GB)
import sys
sys.path.append("..")

import torch
from torch import nn
from torch import onnx
from pathlib import Path
import json

import global_variables as gv
import CNN_model_architecture as cma

class Model_Converter_For_Edge_Device:
	def __init__(self, trained_model_dirname: str):
		self.trained_models_dir = gv.TRAINED_MODELS_DIR
		self.trained_model_dirname = trained_model_dirname
		self.trained_models_path = "../" / Path(self.trained_models_dir)
		self.trained_model_path = self.trained_models_path / self.trained_model_dirname
		self.exported_models_path = Path("models_in_ONNX")
		self.trained_model_hyperparams = self.get_train_config_params()
		self.batch_shape = (
			self.trained_model_hyperparams["batch_size"],
			self.trained_model_hyperparams["color_channels"],
			self.trained_model_hyperparams["image_width"],
			self.trained_model_hyperparams["image_height"]
		)
		self.model = cma.TinyVGG_Architecture_CNN(
			input_shape = self.trained_model_hyperparams["color_channels"],
			hidden_units = self.trained_model_hyperparams["hidden_units"],
			output_shape = self.trained_model_hyperparams["classes_amount"],
			batch_shape = self.batch_shape,
			features_extract_blocks_amount = self.trained_model_hyperparams["model_features_extract_blocks"]
		)

	def main(self):
		self.load_model_weights()
		self.export_model_to_ONNX_format()

	def get_train_config_params(self) -> dict:
		with open(self.trained_model_path / "model_train_config.json", "r") as tcf:
			train_config_params = json.load(tcf)
			return train_config_params

	def load_model_weights(self):
		print("[INFO] Loading model weights to model object...")
		trained_model_weights_path = self.trained_model_path / "trained_CNN_model.pth"
		self.model.load_state_dict(
			torch.load(f = trained_model_weights_path)
		)

	def export_model_to_ONNX_format(self):
		self.model.eval()
		self.exported_models_path.mkdir(exist_ok = True, parents = True)
		print("[INFO] Exporting model to ONNX format...")
		onnx.export(
			model = self.model,
			f = self.exported_models_path / f"model_from_{self.trained_model_dirname}.onnx",
			args = torch.zeros(size = self.batch_shape),
			external_data = False
		)

if __name__ == "__main__":
	model_converter = Model_Converter_For_Edge_Device("training_testN")
	model_converter.main()
	