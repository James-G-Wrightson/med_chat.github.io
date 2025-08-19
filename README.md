# 🚀 This project is published here:
[Click here to go to the live site](https://james-g-wrightson.github.io/med_chat.github.io/)

# Background
The aim of this analysis was to develop a method to use unsupervised topic modelling to model the patient side of a medical chat conversation. The research question was: Can I model the reasons patients visited (/spoke to) their physician?

# Method
Analysis is detailed in the [notebook](BERTopic.html). This analysis is uses the MedDialog (English) [dataset](https://aclanthology.org/2020.emnlp-main.743/).  
It used a [BERTopic](https://arxiv.org/abs/2203.05794) modelling pipeline, and most of the steps in this analysis were taken from the [best practices](https://maartengr.github.io/BERTopic/getting_started/best_practices/best_practices.html), [tips and tricks](https://maartengr.github.io/BERTopic/getting_started/tips_and_tricks/tips_and_tricks.html), and [FAQ](https://maartengr.github.io/BERTopic/faq.html) sections of the very helpful BERTopic website.

# Requirements
I ran this analysis using a Jupyter notebook in Posit's Positron IDE (Code OSS), with a Python 3.10.8 kernel via a Conda venv. Hardware was macOS Sonoma running on M2 silicon. Libraries etc in the [requirements.txt](requirements.txt).