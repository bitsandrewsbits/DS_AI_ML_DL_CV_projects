## Image Classification on CIFAR-10 dataset

#### This is an image classification ML pipeline.
#### It includes:
1. dataset loading
2. datasets preparations, pytorch dataloaders
3. model creation (CNN based on TinyVGG architecture)
4. train/eval loop
5. model training
6. model final evaluation on test dataset
7. logging experiment with model with TensorBoard
8. select the model with the highest accuracy.

#### How to run pipeline:
1. create virt env: *python3 -m venv <your_env_name>*
2. activate virt env: *source <your_env_name>/bin/activate*
3. run py-script with args: *python train_model_manually_hyperparams_selection.py <args_see_in_script>*

#### How to see experiments results on TensorBoard:
1. add execute right to .bash file: *chmod u+x create_env_vars.bash*
2. run bash script for compose env vars: *./create_env_vars.bash*
3. run compose for TensorBoard: *docker compose up*
4. open URL: http://localhost:6006 and look at the results

#### Optimal hyperparameters for this CNN architecture (after my experiments):
*python train_model_manually_hyperparams_selection.py -tmd <experiment_#N> -mfeb 4 -ch 3 -hus 512 -bsz 32 -lr 0.05 -eps 70*

#### Hyperparameters explanation in args:
1. tmd - dirname for experiment
2. mfeb - model_features_extract_blocks
3. ch - color_channels in image
4. hus - hidden_units amount
5. bsz -batch_size
6. lr - learning_rate
7. eps - train epochs

#### How to run images classification on test images:
*python cifar10_images_classification -tmd <experiment_#N>*