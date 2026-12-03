# script to check ONNX model and test in ONNX runtime
import sys
sys.path.append("..")

import onnx
import onnxruntime as ort
from pathlib import Path

import global_variables as gv

def get_ONNX_runtime_session(onnx_model_path: Path):
	if len(get_ONNX_available_providers()) > 0:
		if onnx_model_path.exists():
			ort_session = ort.InferenceSession(onnx_model_path)
		else:
			print("[WARN] ONNX model file was not found!")
			ort_session = None
	else:
		print("[WARN] ONNX providers were not found!")
		ort_session = None
	return ort_session

def get_ONNX_available_providers() -> list:
	print("[INFO] Checking ONNX Executing Providers...")
	onnx_providers = ort.get_available_providers()
	return onnx_providers

if __name__ == "__main__":
	get_ONNX_runtime_session("model_from_training_testN.onnx")