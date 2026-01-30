# References

Add any external references here. This could be links to other documentation, or other resources that are relevant to the project.

## Websites

1. NumPy. n.d. *NumPy Documentation* https://numpy.org/doc/ [accessed 26th January 2026]

2. Polars. n.d. *Polars Documentation* https://docs.pola.rs [accessed 26th January 2026]

3. Wireline Logging Solutions. n.d. *Micro Spherical Focused Logging* https://wirelinelogs.com/micro-spherical-focused-logging/ [accessed 26th January 2026]

4. IHS Markit. 2020. *Log Normalization Overview* https://onlinehelp.ihs.com/Energy/Petra/2020/Content/main_lognormalizationoverview.htm [accessed 27th January 2026]

5. Scikit Development Team. n.d. *Scikit Learn Documentation* https://scikit-learn.org/stable/ [accessed 28th January 2026]

6. Plotly Development Team. n.d. *Plotly Documentation* https://plotly.com/python/ [accessed 27th January 2026]

7. Schlumberger Limited. n.d. *SLB Glossary* https://glossary.slb.com/ [accessed 28th January 2026]

8. XGBoost Development Team. n.d. *XGBoost Documentation* https://xgboost.readthedocs.io/en/stable/ [accessed 28th January 2026]

9. Medium - Representation Learning ML n.d. *Representation Learning* https://medium.com/superlinear-eu-blog/representation-learning-breakthroughs-what-is-representation-learning-5dda2e2fed2e

10. Medium - A Comprehensive Guide to Latent Space in Machine Learning n.d. *Latent Space* https://medium.com/biased-algorithms/a-comprehensive-guide-to-latent-space-in-machine-learning-b70ad51f1ff6

### Stackoverflow

1. [deleting-certain-part-of-file-names](https://stackoverflow.com/questions/73028749/deleting-certain-part-of-file-names)

2. [how-can-i-concat-polars-dataframes-that-have-different-columns](https://stackoverflow.com/questions/72642575/how-can-i-concat-polars-dataframes-that-have-different-columns)

3. [how-to-save-a-trained-model-by-scikit-learn](https://stackoverflow.com/questions/56107259/how-to-save-a-trained-model-by-scikit-learn)

## Books / Papers

1. [Zhang, Mingtian et. al. - Improving VAE-based Representation Learning](https://arxiv.org/pdf/2205.14539)

## Journal Articles

## AI usage

I (Hassan Almarzooq) used Gemini (version: Gemini 3.0 Pro, publisher: Google, URL: https://gemini.google.com/app) to help me understand more about the different DTS logs, and to help with using plotly for the EDA. I did not use it to generate any part of my submission directly.

- Google Gemini (2026). wireline is dts the average of dts1 and dts2. Gemini response to Hassan Almarzooq. Available at: https://gemini.google.com/share/419d43ef9365 (Accessed: 26 January 2026).

- Google Gemini (2026). how to use polars and plotly to plot histograms for all columns. Gemini response to Hassan Almarzooq. Available at: https://gemini.google.com/share/ed2e999a75a5 (Accessed: 27 January 2026).

- [Pytest Debugging](https://gemini.google.com/app/2757f576695875e4) Zuriel Mbonde used Gemini to debug failing test, brainstorm edge cases, and understand how to use temp files for testing.

I (Muhammad Naufal Yunan) used Github Copilot and [chatGPT-5.2](https://chatgpt.com/share/697be4ae-fbf0-800b-8bd2-7e4131f6173a) to help me generate some complicated testing code such as stub function and dummy instance of a class, to help with some logics of a function such as metadata handling in entity file, choosing the mode when extracting feature logs in patching interval. I flagged some code that is generated/assisted by AI and have tested it according to the intention of the code.

I (Xinzhe Yan) used chatGPT-5.2 to structure the interpretation of physical meanings and co-variation among wireline log curves (e.g., GR, resistivity, density) and to inform feature engineering; this included proposing sliding-window statistical features (rolling mean/std) to capture local interval variability for permeability modeling.
- https://chatgpt.com/share/697c8459-c83c-800c-9284-c85b0bf162f2