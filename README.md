

# <div align="center">End-to-End Interrupted Sampling Repeater Jamming Countermeasure Network under Low Signal-to-Noise Ratio

<div style="text-align: justify;">This repository is the official implementation of End-to-End Interrupted Sampling Repeater Jamming Countermeasure Network under Low Signal-to-Noise Ratio. 

<div align="center">
  <p>
    <a href="" target="_blank">
      <img width="60%" src="https://github.com/user-attachments/assets/af1ecef0-2aa7-4bd3-86b6-3120f6dafa30" alt="main.pdf"></a>
  </p>
</div>
<div style="text-align: justify;">
  <p>
    Complex-Valued Encoder–Decoder Network (CVEDNet) is a network designed for suppressing ISRJ interference. It can directly work on complex-valued time-domain signals, achieving end-to-end radar jamming suppression. Compared to conventional methods, the effectiveness of the proposed CVEDNet was validated in terms of jamming suppression capability, echo fidelity, and detection performance indicators, especially under low SNR conditions.
  </p>
</div>

## Training and Inference
### Install
```shell
# Install required packages
pip install -r requirements.txt
```

### Training

```shell
python mat2pt.py
python train.py --config=config/setting.yaml
```

### Test

```shell
python test1.py --config=config/setting.yaml
```

## Results
To visually demonstrate the single-target echo reconstruction performance of CVEDNet, we compared the jammed signal, the clean target echo, and the reconstructed signal output by CVEDNet. Their time-domain waveforms (real part) are shown in the figure below.
<div align="center">
  <p>
    <a href="" target="_blank">
      <img width="39%" src="https://github.com/user-attachments/assets/d6c62d14-8258-45bb-8bdd-6b1af37ad873" alt="main.pdf"></a>
      <img width="40%" src="https://github.com/user-attachments/assets/56cb9bcb-17f1-4c2f-9adc-c7ce49c36292" alt="main.pdf"></a>
  </p>
</div>

The results of signal pulse compression are crucial for extracting the distance and velocity information of a target. The pulse compression results are shown in the figure below.
<div align="center">
  <p>
    <a href="" target="_blank">
      <img width="40%" src="https://github.com/user-attachments/assets/b3485a89-02c1-466e-8239-62e30b85bcc4" alt="main.pdf"></a>
      <img width="40%" src="https://github.com/user-attachments/assets/6a586910-f2c5-4463-85a7-f4692ed5dae4" alt="main.pdf"></a>
  </p>
</div>

The magnified main lobe and side lobe are depicted below.
<div align="center">
  <p>
    <a href="" target="_blank">
      <img width="40%" src="https://github.com/user-attachments/assets/85c04d7b-5e2a-404f-a6e9-31ad080f6540" alt="main.pdf"></a>
      <img width="40%" src="https://github.com/user-attachments/assets/07ca8621-6404-45f5-8aba-71d410866611" alt="main.pdf"></a>
  </p>
</div>



















