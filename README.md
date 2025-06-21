# End-to-End Interrupted Sampling Repeater Jamming Countermeasure Network under Low Signal-to-Noise Ratio

This repository is the official implementation of End-to-End Interrupted Sampling Repeater Jamming Countermeasure Network under Low Signal-to-Noise Ratio. 


## Training and evaluation

### Training

```shell
python DataPreProcess/mat2pt.py
python train.py --config=config/setting.yaml
```

### Inference with Pretrained Model

```shell
python test1.py --config=config/setting.yaml
```


