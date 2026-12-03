# program for CIFAR-10 image classification via CNN model
import torch
from torchvision.datasets import CIFAR10
from torchvision.transforms import v2
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import random
import json
import argparse

import CNN_model_architecture as cnnma
import global_variables as gv
import inference_on_Edge_Dev_modules.create_model_ONNX_runtime as cmort

class Images_Classification:
	def __init__(self, trained_model_dirname: str, add_inference_ONNX_runtime: bool):
		self.datasets_dir = gv.DATASETS_DIR
		self.trained_models_dir = gv.TRAINED_MODELS_DIR
		self.trained_model_dirname = trained_model_dirname
		self.trained_models_path = Path(self.trained_models_dir)
		self.trained_model_path = self.trained_models_path / self.trained_model_dirname
		self.add_inference_ONNX_runtime = add_inference_ONNX_runtime

		self.transforms = v2.Compose([
			v2.ToImage(),
			v2.ToDtype(torch.float32, scale = True)
		])

		self.test_dataset = CIFAR10(
			root = self.datasets_dir,
			train = False,
			download = True,
			transform = self.transforms,
			target_transform = None
		)
		self.classes_names = self.test_dataset.classes
		self.image_shape = self.test_dataset[0][0].shape
		self.train_config_params = self.get_train_config_params()
		self.input_shape = self.train_config_params["color_channels"]
		self.hidden_units = self.train_config_params["hidden_units"]
		self.batch_size = self.train_config_params["batch_size"]
		self.features_extract_blocks_amount = self.train_config_params["model_features_extract_blocks"]
		self.output_shape = len(self.classes_names)
		self.batch_shape = (self.batch_size, self.image_shape[0], self.image_shape[1], self.image_shape[2])

		self.compute_device = "cuda" if torch.cuda.is_available() else "cpu"
		self.model_with_architecture = cnnma.TinyVGG_Architecture_CNN(
			input_shape = self.input_shape,
			hidden_units = self.hidden_units,
			output_shape = self.output_shape,
			batch_shape = self.batch_shape,
			features_extract_blocks_amount = self.features_extract_blocks_amount
		)
		self.test_samples = self.get_random_samples()
		self.test_samples_evaluation = {
			"trained_model_path": self.trained_model_path,
			"eval_results": []
		}

		self.subplots_amount = gv.EVALUATION_SAMPLES_AMOUNT
		self.subplots_rows = gv.EVALUATION_SUBPLOTS_ROWS
		self.subplots_columns = self.subplots_amount // self.subplots_rows

		self.inference_engines = {
			"torch": object,
			"onnx": object
		}
		self.engines_output_logits = {
			"torch": [],
			"onnx": []
		}

	def main(self):
		if self.add_inference_ONNX_runtime:
			onnx_models_path = Path(gv.EDGE_DEVICES_INFERENCE_MODULES_DIR) / Path(gv.ONNX_MODELS_DIR)
			onnx_model_path = onnx_models_path / f"model_from_{self.trained_model_dirname}.onnx"
			self.inference_engines["onnx"] = cmort.get_ONNX_runtime_session(onnx_model_path)
		
		self.load_model_weights()
		self.model_with_architecture.to(self.compute_device)
		self.inference_engines["torch"] = self.model_with_architecture
		
		self.update_samples_eval_data()
		self.make_sample_evaluation()
		self.show_test_samples_evaluation()

		self.compare_pred_logits_by_all_inference_engines()

	def load_model_weights(self):
		print("[INFO] Loading model weights...")
		trained_model_weights_path = self.trained_model_path / "trained_CNN_model.pth"
		self.model_with_architecture.load_state_dict(
			torch.load(f = trained_model_weights_path)
		)

	def get_random_samples(self):
		return random.sample(
			list(self.test_dataset),
			k = gv.EVALUATION_SAMPLES_AMOUNT
		)

	def update_samples_eval_data(self):
		for (image, true_label) in self.test_samples:
			sample_eval_results = {
				"image": image,
				"true_label": true_label,
				"true_class": self.classes_names[true_label],
				"predict_label": '',
				"predict_class": ''
			}
			self.test_samples_evaluation["eval_results"].append(
				sample_eval_results
			)

	def make_sample_evaluation(self):
		print("Making evaluation for test samples...")
		for sample_info in self.test_samples_evaluation["eval_results"]:
			sample_info["predict_label"] = self.get_predicted_label(
				sample_info["image"]
			)
			sample_info["predict_class"] = self.classes_names[sample_info["predict_label"]]

	def get_predicted_label(self, image: torch.Tensor):
		self.model_with_architecture.eval()
		with torch.inference_mode():
			pred_logits = self.get_inference_logits(image)
			pred_probs = torch.softmax(pred_logits, dim = 1)
			pred_label = torch.argmax(pred_probs, dim = 1)
			return pred_label.item()

	def get_inference_logits(self, image: torch.Tensor):
		image_as_batch = image.unsqueeze(dim = 0)
		image_as_batch = image_as_batch.to(self.compute_device)
		if self.add_inference_ONNX_runtime:
			pred_logits_array = self.inference_engines["onnx"].run(
				None, {"set_x": image_as_batch.cpu().numpy()}
			)[0]
			pred_logits = torch.from_numpy(pred_logits_array)
			self.engines_output_logits["onnx"].append(pred_logits)
		
		pred_logits = self.inference_engines["torch"](image_as_batch)
		self.engines_output_logits["torch"].append(pred_logits)
		return pred_logits

	def show_test_samples_evaluation(self):
		fig, ax = plt.subplots(self.subplots_rows, self.subplots_columns)
		for (i, sample_info) in enumerate(self.test_samples_evaluation["eval_results"], 1):
			plt.subplot(self.subplots_rows, self.subplots_columns, i)
			if sample_info["true_class"] == sample_info["predict_class"]:
				plt.title(
					f"True: {sample_info["true_class"]}/"
					f"Pred: {sample_info["predict_class"]}",
					fontsize = 9, c = "green"
				)
			else:
				plt.title(
					f"True: {sample_info["true_class"]}/"
					f"Pred: {sample_info["predict_class"]}",
					fontsize = 9, c = "red"
				)
			plt.imshow(torch.permute(sample_info["image"], (1, 2, 0)))
			plt.axis(False)
		plt.show()

	def compare_pred_logits_by_all_inference_engines(self):
		print("Comparison of ONNX vs Torch logits values after inference:")
		for (torch_logits, onnx_logits) in zip(self.engines_output_logits["torch"], self.engines_output_logits["onnx"]): 
			image_pred_logits_comparison = np.testing.assert_allclose(
				torch_logits.cpu().numpy(),
				onnx_logits.cpu().numpy(),
				rtol = 1e-3,
				atol = 1e-5
			)
			print("Image Pred Logits Comparison:", image_pred_logits_comparison)

	def get_train_config_params(self) -> dict:
		with open(self.trained_model_path / "model_train_config.json", "r") as tcf:
			train_config_params = json.load(tcf)
			return train_config_params

if __name__ == "__main__":
	arg_parser = argparse.ArgumentParser()
	arg_parser.add_argument(
		"-tmd", "--trained_model_dirname",
		help = "Trained model dirname for loading target weights",
		required = True
	)
	arg_parser.add_argument(
		"-aort", "--add_onnx_runtime",
		help = "Add ONNX runtime for inference",
		required = True
	)
	input_args = arg_parser.parse_args()
	trained_model_dirname = input_args.trained_model_dirname
	add_onnx_runtime = input_args.add_onnx_runtime
	images_classification = Images_Classification(trained_model_dirname, add_onnx_runtime)
	images_classification.main()