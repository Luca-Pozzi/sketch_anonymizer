# Sketch anonymizer
A Python-based tool for anonymizing people images through segmentation and sketch-style rendering. The pipeline preserves pose and interaction context while removing biometric facial details.

Here is an exaple of what the sketch-anonymization can do!
<p align="center">
    <img src="./docs/test_img.jpeg" width=50% alt="Me, at my computer, pretending to be focused on the implementation of this repo." align="center">
    <img src="./docs/test_img_segmented.png" width=50% alt="Same image of me at my computer, with a red-ish mask overlayed to my (i.e. person) outline." align="center">
    <img src="./docs/test_img_out.png" width=50% alt="Same image of me at my computer, with the person overlayed with a sketch-style rendering." align="center">
</p>


## Installation
* Download or clone the repo
* Install the requirements with
```
pip install -r requirements.txt
```
* Download the required model(s) as described in [models/README](./models/README.md)

## Use
Go through the [`sketch_anonymizer` notebook](./sketch_anonymizer.ipynb) to upload an image, and overlay people with their sketch-style rendering.

*OR*

Go through the [`blur_anonymizer` notebook](./blur_anonymizer.ipynb) to upload an image or video, and blur people face.
<br>Here an example of video-blur anonymization:
<p align="center">  
    <img src="./docs/test_vid.gif" width=45% alt="Short video of me walking around in lab." align="center">
    <img src="./docs/test_vid_out.gif" width=45% alt="Short video of me walking around in lab, with blurred face region." align="center">
</p>

## Author
* Luca :envelope: [luca6.pozzi@mail.polimi.it](mailto:luca6.pozzi@mail.polimi.it)