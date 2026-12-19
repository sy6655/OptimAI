# OptimAI

SAM(Sharpness-Aware Minimization)을 적용했을 때 최종 가중치 주변의 손실과 테스트 성능이 어떻게 달라지는지 비교합니다. CIFAR-10과 CIFAR-100에서 ResNet-18을 학습하며, perturbation 방향과 SAM 적용 시점을 바꿔 정확도, 손실, sharpness를 측정합니다.

## 설치

Python 3.10 이상을 기준으로 작성된 코드입니다.

```bash
python -m pip install -r requirements.txt
```


## 학습 및 분석

아래 명령은 CIFAR-10에서 같은 seed로 SGD와 SAM을 학습하고 결과를 집계합니다. 

```bash
python analyze.py --runs runs/cifar10 --init-plan --matching-plan configs/matching.json

python train.py --config configs/cifar10.json --method sgd --seed 0 --device cuda --download
python train.py --config configs/cifar10.json --method sam --seed 0 --rho 0.05 --device cuda

python analyze.py --runs runs/cifar10
```

다른 조건을 실행하려면 `--method`와 `--seed`를 바꿉니다. CIFAR-100은 `configs/cifar100.json`과 `runs/cifar100`을 사용합니다. `--rho`는 학습 시 perturbation 반경이며, 측정 반경은 설정 파일의 `measurement`에서 지정합니다.

## 결과와 체크포인트

각 실험의 결과는 `runs/<dataset>/<run_name>/`에 저장됩니다.

| 파일 | 내용 |
| --- | --- |
| `history.jsonl` | Epoch별 정확도, 손실, 학습률입니다. |
| `summary.json` | 최종 성능과 sharpness, Hessian 측정값입니다. |
| `last.pt` | 학습을 재개할 수 있는 최신 체크포인트입니다. |
| `final.pt` | 최종 평가에 사용한 모델입니다. |

저장된 모델을 다시 측정하려면 `measure.py`에 체크포인트 경로를 전달합니다. 결과는 모델과 같은 폴더에 `remeasured.json`으로 저장됩니다.

```bash
python measure.py runs/cifar10/cifar10_resnet18_sam_rho0.05_seed0/final.pt --device cuda
```

학습을 이어서 실행하려면 `last.pt`를 사용합니다.

```bash
python train.py --resume runs/cifar10/cifar10_resnet18_sam_rho0.05_seed0/last.pt --device cuda
```

조건별 집계와 그래프는 `runs/<dataset>/analysis/`에서 확인할 수 있습니다.
