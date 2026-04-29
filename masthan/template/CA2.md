# [cite_start]Visual Harmonies: Investigating the Impact of Album Cover Image Features on Music Genre Image Classification for Top Spotify Artists in the USA [cite: 1, 2, 3]

[cite_start]1 [cite: 4]

## [cite_start]Abstract [cite: 5]
[cite_start]The blend of music and art seen on album covers has interested the music world for a while. [cite: 6] [cite_start]Beyond visual representations, album covers convey nuanced cues about musical styles and genres. [cite: 7] [cite_start]As the landscape of music streaming evolves, accurate genre classification becomes pivotal for enhancing user experience. [cite: 8] [cite_start]This research investigates the impact of album cover characteristics such as colour, texture, and shape on image classification models. [cite: 9] [cite_start]Focused on top Spotify artists in the US, the study offers insights into the relationship between visual aesthetics and music in digital platforms. [cite: 10] [cite_start]Departing from traditional audio-based classification, this study plans to use album artwork images. [cite: 11] [cite_start]Leveraging computer vision techniques and classification models like Convolutional Neural Networks (CNNs), Support Vector Machines (SVMs), and K-Nearest Neighbour (KNNs), the research aims to refine genre categorization. [cite: 12] [cite_start]Through meticulous data sourcing, preprocessing, modelling, and evaluation, this study aims to provide practical implications for enriching user experience in music streaming services, emphasizing transparency and fairness in model development. [cite: 13] 

[cite_start]**Keywords:** Image classification, feature extraction, music, album artwork [cite: 14]

## [cite_start]1. Introduction [cite: 15]
[cite_start]The intersection of music and visual art in the form of album covers has long been a captivating aspect of the music industry. [cite: 16] [cite_start]Album covers not only serve as visual representations of an artist's work but also convey subtle cues about the music's style and genre. [cite: 17] [cite_start]As the music streaming landscape evolves, the need for accurate and efficient methods of categorizing music genres becomes increasingly essential to enhancing user experience on music streaming platforms. [cite: 18] [cite_start]This research delves into the fusion of music and visual features by investigating the impact of album cover image characteristics, including colour, texture, and shape, on the accuracy of music genre classification models. [cite: 19] [cite_start]By focusing on the most popular Spotify artists in the United States, this study aims to provide valuable insights into the relationship between visual elements and musical genres, contributing to the broader understanding of the symbiotic relationship between visual aesthetics and music in contemporary digital platforms. [cite: 20] [cite_start]The project not only addresses a pertinent research gap but also holds practical implications for refining the categorization of music genres in streaming services, offering an innovative perspective on the role of visual content in enhancing the user experience. [cite: 21]

[cite_start]2 [cite: 22]

[cite_start]There has been an extensive amount of research conducted in the area of music classification. [cite: 23] [cite_start]Various models and types of data have been trailed and tested over the past number of years. [cite: 24] (Siddiquee et al. 2023)[cite_start], (Jang 2023), (Masruroh et al. 2023), (Sai & Kalaiarasi 2023), and (Wang et al. 2023) have all used the GTZAN datasets for music genre classification. [cite: 25] This dataset consists of audio files. [cite_start]This research project aims to break away from this trend and use features extracted from the album cover images. [cite: 26] (Datta et al., 2021) [cite_start]and (Yuwono et al., 2023) used the musical metrics from the Spotify API in their research. [cite: 27] [cite_start]The research will explore the other data available in this API. [cite: 28] 

[cite_start]The above research problem motivates the following research question: How can image classification models harness album cover features such as colour, texture, and shapes to identify music genres from the most popular artists on Spotify in the United States of America? [cite: 29] [cite_start]How does the accuracy of each image classification model (Convolutional Neural Networks (CNNs), Support Vector Machines (SVMs), and K-Nearest Neighbour (KNNs)) compare to one another? [cite: 30]

This document will be divided into 3 sections with several subsections in each. [cite_start]The sections are as follows. [cite: 31]
* [cite_start]1. Introduction - This section will outline the motivation for the proposed research. [cite: 32] [cite_start]It will briefly cover the previous work conducted in this area. [cite: 33] [cite_start]Finally, a research question will be set out that this study hopes to provide insight into. [cite: 34]
* [cite_start]2. Literature Review The literature review will analyse previous work in this area under several headings. [cite: 35] It will look at image classification projects. [cite_start]The datasets that have been used in music genre classification and how this project aims to break away from current trends. [cite: 36] [cite_start]It will analyse previous work conducted using the models proposed for this project. [cite: 37]
* [cite_start]3. Research Method and Specification - The research methodology will be addressed in this section. [cite: 38] [cite_start]It will detail how a solution to the research question. [cite: 39] [cite_start]The steps for data collection, data preprocessing, data modelling, and data validation will be covered as well. [cite: 40]

[cite_start]The last section will address any ethical issues that may arise during the research project. [cite: 41]

## [cite_start]2. Literature Review [cite: 42]
[cite_start]There have been many studies published regarding music classification This section will outline the different datasets, models, and methods used for music classification. [cite: 43] [cite_start]It will also critically analyse the work completed by others and highlight where this research project will add this work. [cite: 44]

### [cite_start]A. Image classification [cite: 45]
(Marcellus et al., 2021)[cite_start], (Prathyushaa et al., 2021), and (Rao & Kulkarni, 2017) all conducted research in image classification. [cite: 46] 

(Marcellus et al., 2021) [cite_start]uses data from The Movie Database, consisting of movie posters, to train and evaluate a CNN model. [cite: 47] [cite_start]The study classifies movie genres into five main categories: action, comedy, fantasy, horror, and romance. [cite: 48] [cite_start]Colours from the movie posters were extracted in RGB format. [cite: 49] [cite_start]The paper doesn't specify if an algorithm such as k-means clustering was used to extract the colours. [cite: 50] The colour values were adjusted to account for the light in the cinema lobby. [cite_start]This combined with multi-labelled 3 [cite: 51, 52] posters could impact the model's performance. [cite_start]The constant used to neutralize lighting conditions might not be optimal for all scenarios. [cite: 53]

(Prathyushaa et al., 2021) [cite_start]discusses developing and evaluating models for converting Western music notation to its Carnatic music equivalent. [cite: 54] [cite_start]The research uses image processing models with transfer learning and classification techniques to achieve this. [cite: 55] [cite_start]Images of sheet music are used to train the 3 different CNN models ResNet50, VGG16, and Inception V3. [cite: 56] [cite_start]A simple CNN is used as a baseline for performance metrics. [cite: 57] (Prathyushaa et al., 2021) [cite_start]models offer practical solutions for musicians and researchers in the field of music notation image conversion. [cite: 58] [cite_start]The use of prebuild models such as the ones used by (Prathyushaa et al., 2021) may help this project achieve higher accuracy scores. [cite: 59]

(Rao & Kulkarni, 2017) [cite_start]provides an overview of the challenges and existing techniques in leaf plant image classification. [cite: 60] [cite_start]It emphasizes the effectiveness of image enhancement, feature extraction, and Deep Neural Network classification. [cite: 61] (Rao & Kulkarni, 2017) [cite_start]enhance the leaf images by applying an entropy maximization technique and auto-regressive modelling. [cite: 62] [cite_start]The entropy maximization technique can make images more distinguishable and informative. [cite: 63] [cite_start]Auto-regressive modelling correlates the relationship between pixels in an image, this can improve low-quality images. [cite: 64] [cite_start]The project will access the quality of the images from the Spotify API and may deploy these techniques to improve image quality and classification accuracy. [cite: 65] (Rao & Kulkarni, 2017) [cite_start]used segmentation to extract shapes from their leaf plant images. [cite: 66] This technique will be investigated for extracting images from album artwork images. [cite_start]The model achieved an accuracy score of 96%. [cite: 67]

### [cite_start]B. Data selection [cite: 68]
[cite_start]Selecting the right data for a project is crucial because it determines what information we can learn and how accurate our conclusions will be. [cite: 69] [cite_start]The next section will look at the different datasets that appeared in some image classification projects. [cite: 70]

#### [cite_start]1) GTZAN dataset [cite: 71]
[cite_start]Going through the previous work in music genres classification a pattern emerged about the dataset that was used in several research projects. [cite: 72] [cite_start]The GTZAN dataset appeared in several projects (Alam Siddiquee et al., 2023), (Jang, 2023), (Masruroh et al., 2023), and (Wang et al., 2023). [cite: 73] [cite_start]This dataset consists of audio files from 10 different genres, there are 100 songs in each genre. [cite: 74] [cite_start]The dataset also includes a visual representation of each file. [cite: 75] [cite_start]This dataset would be considered old as the data was collected between 2000 and 2001. This research project will use a different data source, Spofity API and the most popular Spotify Artists in the US. [cite: 76]

(Alam Siddiquee et al., 2023) [cite_start]performed a spectrogram analysis on the images included in the GTZAN dataset. [cite: 77] [cite_start]The spectrogram analysis produced images that showed patterns in the audio for the different songs in each genre. [cite: 78] [cite_start]The study focused on three genres: Classical, Pop, and Rock. [cite: 79] [cite_start]Features are extracted from the images and are converted into statistical data that will be used to train the classification model. [cite: 80] (Wang et al., 2023) applied a similar methodology in their research paper. [cite_start]This project also used the GTZAN dataset. [cite: 81] [cite_start]This created Mel Spectrogram image but focused on the characteristic of the human each, decibels (dBs). [cite: 82] (Jang, 2023) [cite_start]and (Masruroh et al., 2023) also apply this same methodology of creating a Mel Spectrogram image and extracting features that will be used to train models. [cite: 83]

[cite_start]The research projects detailed above all used the GTZAN with the goal of classifying music into genres. [cite: 84] [cite_start]Most of the works focused on converting music audio into images and then extracting features from these images. [cite: 85] [cite_start]This project will apply a similar methodology but will focus on the album artwork images as opposed to the audio. [cite: 86] [cite_start]This project will also move away from the GTZAN dataset and instead use data sourced from the Spotify API. [cite: 87] [cite_start]The next section will focus on the work that used the Spotify API as a data source. [cite: 88]

#### [cite_start]2) Spotify API [cite: 89]
(Datta et al., 2021) [cite_start]and (Yuwono et al., 2023) used data taken from the Spotify API for their respective research projects. [cite: 90] [cite_start]Both projects focused on the metrics available for each song in the Spotify API. [cite: 91] [cite_start]These metrics include items such as beats per minute, loudness, tempo, and popularity. [cite: 92] [cite_start]The papers used a correlation matrix to identify which features would be best suited to train their respective models. [cite: 93] [cite_start]With there being a small amount of research conducted using data taken from the Spotify API this project aims to inspire more work to be carried out. [cite: 94]

[cite_start]The next section will look at the models that will be used in this research project and how they have been previously utilised for music genre classification problems. [cite: 95]

### [cite_start]C. Classification Models [cite: 96]
[cite_start]This research project proposes to train CNNs, SVMs, and KNN(KNN) models and to assess the performance of each model at classifying image features extracted from album artwork into music genres. [cite: 97]

#### [cite_start]1) K-Nearest Neighbour [cite: 98]
(Alam Siddiquee et al., 2023)[cite_start], (Sai & Kalaiarasi, 2023), and (Wu & Liu, 2020) used the KNN model in their research projects. [cite: 99] (Alam Siddiquee et al., 2023) [cite_start]achieved an accuracy score of 90% when classifying images into three separate music genres, Classical, Pop, and Rock. [cite: 100] (Sai & Kalaiarasi, 2023) [cite_start]trained the model using various metrics from the GTZAN dataset. [cite: 101] They achieved a lower accuracy score of 56%. (Sai & Kalaiarasi, 2023) [cite_start]tried to classify more genres than (Alam Siddiquee et al., 2023) which may be the reason their model produced a lower accuracy score. [cite: 102] (Wu & Liu, 2020) [cite_start]enhanced the KNN algorithm by creating a double weighted KNN algorithm. [cite: 103] [cite_start]With the enhancements to the algorithm, they were able to achieve an average accuracy score of 82%. [cite: 104]

#### [cite_start]2) Support Vector Machines [cite: 105]
(Costa et al., 2012) [cite_start]and (Yuwono et al., 2023) both used the SVM model for their research projects. [cite: 106] (Costa et al., 2012) [cite_start]extracted two features from the spectrogram images that were created. [cite: 107] [cite_start]They compared the performance of two different features Gray Level Co-occurrence Matrix (GLCM) and Local Binary Pattern (LBP). [cite: 108] The model performed well for both features. [cite_start]They achieved an accuracy score of 70% for GLCM and 80% for LBP. [cite: 109] [cite_start]Their study focused on one genre of music, Latin and the subgenres within this. [cite: 110] The performance of their model could fall if there are more genres introduced in the training phase. [cite_start]This study 4 5 [cite: 111, 112, 113] [cite_start]will focus on multiple genres which should give a better picture of how the SVM algorithm performs for music genre classification. [cite: 114]

(Yuwono et al., 2023) [cite_start]use a correlation matrix to identify which musical features would be best to use for training their SVM algorithm. [cite: 115] [cite_start]The musical features they focused on are taken from the Spotify API. [cite: 116] [cite_start]Beats per minute, liveness, and energy all had the highest correlation but all of them were less than 0.3. [cite: 117] The model's performance was evaluated using 4 different kernels. [cite_start]All kernels achieved good accuracy scores ranging from 67% to 78%. [cite: 118] [cite_start]This project will emulate the work done by (Yuwono et al., 2023) by using the SVM model, 3 features from album artwork images. [cite: 119]

#### [cite_start]3) Convolutional Neural Networks [cite: 120]
(Jang, 2023)[cite_start], (Masruroh et al., 2023), (Wang et al., 2023), and (Marcellus et al., 2021) all trained a CNN for their research projects. [cite: 121] (Jang, 2023) [cite_start]creating Mel Spectrogram images and extracting features from them. [cite: 122] [cite_start]Results suggested that factors like validation split, and filter size significantly impact accuracy, while epochs had minimal effect. [cite: 123] (Jang, 2023) [cite_start]focuses heavily on tuning parameters for enhancing accuracy but lacks a thorough evaluation of the model's performance metrics beyond accuracy, such as precision, recall, or F1 score. [cite: 124] [cite_start]This project will consider all these metrics when evaluating the performance of the CNN model. [cite: 125]

(Masruroh et al., 2023) [cite_start]creates Mel-frequency cepstral coefficients images using the data from the GTZAN. [cite: 126] (Masruroh et al., 2023) [cite_start]incorporates data augmentation techniques and CNN model architecture to enhance the classification accuracy of the model. [cite: 127] [cite_start]However, the rationale behind specific choices, such as the number of segments for song division or the dropout rates, could be further elaborated to provide deeper insights into the experimental design. [cite: 128] [cite_start]The model achieves an accuracy score of 88%. [cite: 129]

(Wang et al., 2023) [cite_start]also use the GTZAN dataset for pretraining and small user-owned datasets for fine-tuning via transfer learning. [cite: 130] The feature extraction process uses Mel spectrograms. [cite_start]Additionally, techniques like dropout and batch normalization are employed to prevent overfitting during model training. [cite: 131] [cite_start]These techniques will be utilized in this research project to improve the accuracy of the CNN model. [cite: 132]

## [cite_start]3. Research Method & Specification [cite: 133]

### [cite_start]A. Research Method [cite: 134]
[cite_start]The research method for this project involves leveraging the Spotify API to gather image data on the most popular artists on Spotify in the US with the aim of classifying them into genres. [cite: 135] [cite_start]These images combined with the existing dataset sources online will form the basis of a new dataset for analysis. [cite: 136] [cite_start]The primary features of interest to be extracted from these album images include colours, texture patterns, and shape characteristics. [cite: 137] [cite_start]To extract these features, advanced computer vision techniques will be employed, including k-means clustering for colour extraction, texture analysis using methods like Gabor filters or Local Binary Patterns (LBP), and shape detection algorithms such as contour detection. [cite: 138] [cite_start]Once the feature extraction is completed, different classification models will be trained on the extracted features, including CNNs, SVMs, and KNN. [cite: 139, 140]

[cite_start]The CNN model will serve as the primary feature extractor due to its effectiveness in image data analysis. [cite: 141] [cite_start]The SVM and KNN models will be utilized for post-processing and ensemble learning, respectively, to refine the classification results and enhance accuracy. [cite: 142] [cite_start]Hyperparameter tuning will be performed on both SVM and KNN using techniques like grid search or cross-validation to optimize their performance and ensure the best classification outcomes. [cite: 143] 

[cite_start]This research method aims to explore the synergies between music genre classification and image analysis techniques, ultimately providing insights into the effectiveness of different models and approaches in classifying music genres based on album image features. [cite: 144]

### [cite_start]B. Research Resources [cite: 145]
* [cite_start]Data Sourcing [cite: 146] [cite_start]-> kaggle, Spotify [cite: 150] [cite_start]-> Combined Dataset [cite: 151]
* [cite_start]Data preprocessing [cite: 147] [cite_start]-> Combined Dataset -> Colour Texture Shape [cite: 152, 153] -> Image Features
* [cite_start]Data Modelling [cite: 148] [cite_start]-> Image Features -> Train [cite: 154][cite_start], Test [cite: 156] [cite_start]-> CNN [cite: 157][cite_start], SVM [cite: 158][cite_start], KNN [cite: 159] [cite_start]-> PM [cite: 161, 162, 163]
* [cite_start]Data Evaluation [cite: 149] [cite_start]-> Performance Metrics [cite: 164] [cite_start]-> Display and Compare results of models [cite: 165]

[cite_start]6 [cite: 166]

**Fig. [cite_start]1 Process Diagram** [cite: 167]

#### [cite_start]1) Data sourcing [cite: 168]
[cite_start]The data for this research project will be sourced from two separate locations. [cite: 169] [cite_start]A dataset containing a list of the most popular Spotify artists in the United States of America was sourced from Kaggle. [cite: 170] [cite_start]This dataset contains information about the artists such as their name, Spotify artist URI, age, gender, and any genres that are associated with their music. [cite: 171] [cite_start]Using the Python package Tekore to access the Spotify API a second dataset will be created that contains the images of all the albums available for each artist on the Spotify platform. [cite: 172] [cite_start]The Spotify artist URI from the first dataset will be used to query the API and gather the relevant information. [cite: 173]

#### [cite_start]2) Data preprocessing [cite: 174]
[cite_start]The Spotify API provided a URL to the album cover image. [cite: 175] [cite_start]The first step of the preprocessing will involve converting these URLs to images and then saving them to the cloud. [cite: 176] [cite_start]Python will be used to convert the image URLs into jpg images. [cite: 177] This will be saved to the Microsoft OneDrive cloud service. [cite_start]The preprocessing steps for extracting the image features vary. [cite: 178] [cite_start]The K-Means Clustering algorithm will be used to extract the most dominant colours from each album cover as an RGB value, see Fig. 2. [cite: 179]

[cite_start]250 [cite: 180][cite_start], 200 [cite: 181][cite_start], 160 [cite: 182][cite_start], 180 [cite: 183][cite_start], 150 [cite: 184][cite_start], 200 [cite: 185][cite_start], 100 [cite: 186][cite_start], 220 [cite: 187][cite_start], 50 [cite: 188][cite_start], 240 [cite: 189][cite_start], 200 [cite: 190][cite_start], 175 [cite: 191][cite_start], 150 [cite: 192][cite_start], 125 [cite: 193][cite_start], 100 [cite: 194][cite_start], 75 [cite: 195][cite_start], 50 [cite: 196][cite_start], 25 [cite: 197] 
[cite_start]7 [cite: 198]

**Fig. [cite_start]2 (Thakkar, 2019)** [cite: 199]

[cite_start]Texture features will be extracted using the Skimage Python package. [cite: 200] [cite_start]The Gray Level Co-occurrence Matrix (GLCM) will be used to gather the contrast, correlation, dissimilarity, energy, and homogeneity of each album cover. [cite: 201] [cite_start]The final feature that will be extracted are the most common shape in each album cover. [cite: 202] [cite_start]Using OpenCV and Python shapes will be extracted from the images and assigned genre labels. [cite: 203]

#### [cite_start]3) Data modelling [cite: 204]
[cite_start]The album artwork will be processed and colour features, texture features, and shapes will be extracted from the album artwork. [cite: 205] [cite_start]This feature will be assigned genre labels based on the artist on the album artwork. [cite: 206] [cite_start]This research project will train 3 models, CNN, k-nearest neighbour, and support vector machines. [cite: 207] [cite_start]The data will be split test and train, each model will be trained using the data for each image feature. [cite: 208] [cite_start]Google Colab will be used to train the models as it has access to powerful servers, and it will be quicker than training the models locally. [cite: 209]

[cite_start]The accuracy of the models will be improved through various techniques, including hyperparameter tuning, dropout, and batch normalization. [cite: 210] [cite_start]Hyperparameter tuning involves systematically searching for the optimal combination of model hyperparameters, such as learning rate, batch size, and regularization strength, using methods like grid search or random search. [cite: 211] [cite_start]This process helps fine-tune the model to achieve better performance on the validation set. [cite: 212]

[cite_start]Dropout regularization will be applied during training to prevent overfitting by randomly dropping out a fraction of neurons during each training iteration, encouraging the model to learn more robust and generalizable features. [cite: 213] [cite_start]Batch normalization will also be utilized for the CNN model to stabilize and accelerate the training process by normalizing the activations of each layer, reducing internal covariate shifts and allowing for higher learning rates. [cite: 214] [cite_start]Feature scaling will be deployed for the SVM and KNN algorithms. [cite: 215] [cite_start]The standardizing or normalizing of input features can improve the convergence and performance of these models, especially when features have different scales or distributions. [cite: 216]

[cite_start]8 [cite: 217]

#### [cite_start]4) Data Evaluation [cite: 218]
[cite_start]The features listed above will be utilized to train several music genre classification models, with genre labels assigned based on the artist depicted in the album artwork. [cite: 219] [cite_start]The performance of each model will be rigorously assessed, comparing their accuracy, precision, and recall metrics. [cite: 220] [cite_start]The evaluation aims to provide insights into the effectiveness of different image features in enhancing the accuracy of music genre classification models for the most popular Spotify artists in the United States of America. [cite: 221]

[cite_start]Other resources for evaluation are visualization techniques, including confusion matrices, ROC curves, and precision-recall curves, which can help interpret the models' behaviour and identify areas of improvement. [cite: 222] [cite_start]Furthermore, qualitative analysis of misclassified samples can offer a deeper understanding of the models' limitations and potential biases. [cite: 223]

### [cite_start]C. Ethical Considerations of the Research [cite: 224]
[cite_start]The areas of focus for ethical consideration are bias, fairness, transparency, and explainability. [cite: 225]

#### 1) Bias and Fairness
[cite_start]Bias and fairness are some of the ethical considerations to be aware of in the dataset. [cite: 226] [cite_start]This could be something such as the underrepresentation of certain artists or genres. [cite: 227] [cite_start]Steps that will be taken to reduce bias and ensure fairness include focusing on non-discriminatory features, genre imbalances will be addressed in the preprocessing stage and a feature importance analysis will be conducted if needed to see which input features contribute most to the model's predictions. [cite: 228]

#### [cite_start]2) Transparency and explainability [cite: 229]
[cite_start]As there is a small amount of work done in this area it is important to provide comprehensive documentation of the research methods, including data collection procedures, preprocessing steps, model architectures, and evaluation metrics. [cite: 230] [cite_start]The code and any newly created datasets are to be made available online to ensure full transparency for any future work in this area. [cite: 231]

### [cite_start]D. Project Plan [cite: 232]

| [cite_start]Task [cite: 233] | Jan-24 | Feb-24 | Mar-24/Apr-24 | May-24 | Jun-24 | Jul-24 | Aug-24 | Legend |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Background Reading | | | | | | | | Completed |
| Literature Review | | | | | | | | In Progress |
| CA1 | | | | | | | | Not Started |
| CA2 - Proposal | | | | | | | | |
| Data Sourcing | | | | | | | | |
| Data Preprocessing | | | | | | | | |
| Data Modelling | | | | | | | | |
| Data Evaluation | | | | | | | | |
| First Draft | | | | | | | | |
| Final Draft | | | | | | | | |
| Submit Final Draft | | | | | | | | |

**Fig. [cite_start]3 Project Plan** [cite: 234]

* [cite_start]Background Reading: Completed [cite: 235]
* Literature Review: Most of the literature review will be completed in the proposal. [cite_start]Further works may be added as the development of the models begins or if new ideas are added to the project. [cite: 236, 237]
* [cite_start]CA1: Completed [cite: 238]
* [cite_start]CA2-Proposal: Outlines the work that will be completed, and the approach taken. [cite: 239]
* Data Sourcing: Gater data from Spotify API. [cite_start]The target is to spend 1-2 weeks writing and running the code. [cite: 240]
* Data Preprocessing: Preparing the data for the models. [cite_start]The target is to spend 1-2 weeks. [cite: 241]
* Data Modelling: Training, experimenting, and fine-tuning models. [cite_start]1 week per model, writing code, testing, and fine-tuning. [cite: 242]
* Data Evaluation: Evaluating the results from the models. [cite_start]Writing code for graphs to display results. [cite: 243]
* [cite_start]First Draft: Completed work that will be submitted to the supervisor for feedback and provisional grade. [cite: 244]
* [cite_start]Final Draft: Using feedback from the supervisor make final edits to the thesis. [cite: 245]
* [cite_start]Submit Final Draft: Submit the final thesis, code, datasets, presentation, and configuration manual. [cite: 246]

## [cite_start]REFERENCES [cite: 247]
* [cite_start]Alam Siddiquee, Md.N., Hossain, Md.A. and Wahida, F. (2023) 'An effective machine learning approach for music genre classification with Mel Spectrograms and KNN', 2023 International Conference on Communication, Circuits, and Systems (IC3S) [Preprint]. [cite: 248] [cite_start]doi:10.1109/ic3s57698.2023.10169397. [cite: 249]
* Costa, Y.M. et al. (2012) [cite_start]'Comparing textural features for music genre classification', The 2012 International Joint Conference on Neural Networks (IJCNN) [Preprint]. [cite: 250] [cite_start]doi:10.1109/ijcnn.2012.6252626. [cite: 251]
* Datta, A. et al. (2021) [cite_start]'Multi-class classification of different region pop songs using Spotify Database', 2021 5th International Conference on Electronics, Communication and Aerospace Technology (ICECA) [Preprint]. [cite: 252] [cite_start]doi:10.1109/iceca52323.2021.9675998. [cite: 253]
* [cite_start]Friconnet, G. (2023) 'A K-means clustering and histogram-based colorimetric analysis of metal album artworks: The colour palette of metal music', Metal Music Studies, 9(1), pp. 77-100. [cite: 254] [cite_start]doi:10.1386/mms_00095_1. [cite: 255]
* Hrizi, D. et al. (2023) [cite_start]'Lung cancer detection and nodule type classification using image processing and machine learning', 2023 International Wireless Communications and Mobile Computing (IWCMC) [Preprint]. [cite: 256] [cite_start]doi:10.1109/iwcmc58020.2023.10183237. [cite: 257]
* [cite_start]Jang, Y. (2023) 'Music genre classification with CNN model evaluation', 2023 14th International Conference on Information and Communication Technology Convergence (ICTC) [Preprint]. [cite: 258] [cite_start]doi:10.1109/ictc58733.2023.10392772. [cite: 259]
* [cite_start]9 [cite: 260] [cite_start]10 [cite: 261]
* [cite_start]Marcellus, M., Herwindiati, D.E. and Hendryli, J. (2021) 'Movie poster genre classification with CNN', 2021 IEEE Seventh International Conference on Multimedia Big Data (BigMM) [Preprint]. [cite: 262] [cite_start]doi:10.1109/bigmm52142.2021.00020. [cite: 263]
* Masruroh, S.U. et al. (2023) [cite_start]'Classification of popular music genre using CNN method with data augmentation', 2023 Eighth International Conference on Informatics and Computing (ICIC) [Preprint]. [cite: 264] [cite_start]doi:10.1109/icic60109.2023.10381995. [cite: 265]
* [cite_start]Prathyushaa, V.K., Chandrasekar, P.S. and Anuradha, R. (2021) 'A comparative study of image classification models for western notation to carnatic notation: Conversion of western music notation to Carnatic music notation', 2021 Fifth International Conference on I-SMAC (IoT in Social, Mobile, Analytics and Cloud) (I-SMAC) [Preprint]. [cite: 266] [cite_start]doi:10.1109/i-smac52330.2021.9641052. [cite: 267]
* Rao, A. and Kulkarni, S.B. (2017) [cite_start]'An improved technique of plant leaf classificaion using hybrid feature modeling', 2017 International Conference on Innovative Mechanisms for Industry Applications (ICIMIA) [Preprint]. [cite: 268] [cite_start]doi: 10.1109/icimia.2017.7975579. [cite: 269]
* [cite_start]Sai, M.P. and Kalaiarasi, S. (2023) 'Implementation of music genre classification using support vector clustering algorithm and KNN classifier for improving accuracy', 2023 Eighth International Conference on Science Technology Engineering and Mathematics (ICONSTEM) [Preprint]. [cite: 270] [cite_start]doi:10.1109/iconstem56934.2023.10142741. [cite: 271]
* Thakkar, S. (2019) Dominant colors in an image using K-means clustering, Medium. [cite_start]Available at: [https://medium.com/buzzrobot/dominant-colors-in-an-image-using-k-means-clustering-3c7af4622036](https://medium.com/buzzrobot/dominant-colors-in-an-image-using-k-means-clustering-3c7af4622036) (Accessed: 28 February 2024). [cite: 272]
* Wang, Y. et al. (2023) [cite_start]'Novel music genre classification system using transfer learning on a small dataset', 2023 IEEE/ACIS 21st International Conference on Software Engineering Research, Management and Applications (SERA) [Preprint]. [cite: 273] [cite_start]doi:10.1109/sera57763.2023.10197805. [cite: 274]
* [cite_start]Wu, M. and Liu, X. (2020) 'A double weighted KNN algorithm and its application in the music genre classification', 2019 6th International Conference on Dependable Systems and Their Applications (DSA) [Preprint]. [cite: 275] [cite_start]doi:10.1109/dsa.2019.00051. [cite: 276]
* [cite_start]Xu, X. (2023) 'Research on multi-labels image classification based on self-supervised model', 2022 International Conference on Image Processing and Computer Vision (IPCV) [Preprint]. [cite: 277] [cite_start]doi:10.1109/ipcv57033.2023.00017. [cite: 278]
* Yuwono, A. et al. (2023) [cite_start]'Music genre classification using support Vector Machine Techniques', 2023 International Conference on Information Management and Technology (ICIMTech) [Preprint]. [cite: 279] [cite_start]doi:10.1109/icimtech59029.2023.10277842. [cite: 280]