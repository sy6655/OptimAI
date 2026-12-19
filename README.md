# SAM의 일반화 성능과 Flatness

CIFAR-10과 CIFAR-100에서 ResNet-18을 학습해 SGD, SAM, random perturbation, Early/Late SAM, SWA의 정확도와 sharpness를 비교합니다.

## 실행 방법

Python 3.10 기준으로 작성되었습니다.

```bash
python -m pip install -r requirements.txt

python analyze.py --runs runs/cifar10 --init-plan --matching-plan configs/matching.json
python train.py --config configs/cifar10.json --method sgd --seed 0 --device cuda --download
python train.py --config configs/cifar10.json --method sam --rho 0.05 --seed 0 --device cuda
python analyze.py --runs runs/cifar10
```

`--method`에 `rp`, `early_sam`, `late_sam`, `swa`를 지정해 다른 조건도 실행할 수 있습니다. CIFAR-100은 `configs/cifar100.json`과 `runs/cifar100`을 사용합니다.


