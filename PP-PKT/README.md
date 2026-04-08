# PP-PKT
## Usage
### Train and test
```python
python train.py --dataset_name atcoder_c --num_exercises 1671 --do_test True
python train.py --dataset_name aizu_cpp --num_exercises 2207 --do_test True

python train.py --dataset_name aizu_cpp --num_exercises 2207 --do_test True --alpha 0.5 --beta 0.5 --plagiarism_weight 0.0

python train.py --dataset_name atcoder_c --num_exercises 1671 --do_test True --alpha 0.5 --beta 0.5 --plagiarism_weight 0.0
```
### Train only
```python
python train.py --dataset_name atcoder_c --num_exercises 1671
python train.py --dataset_name aizu_cpp --num_exercises 2207
```
### Test only
```python66
python test.py --dataset_name atcoder_c
python test.py --dataset_name aizu_cpp
```