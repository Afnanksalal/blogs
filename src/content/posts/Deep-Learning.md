---
title: "Deep learning, from one neuron to U-Net"
date: 2024-09-01
description: "My notes on deep learning, written the way it finally made sense to me: neurons, CNNs, and why U-Net is shaped like a U."
tags:
  - Deep Learning
  - UNET
  - CNN
  - RESNET
  - Transformers
---

These are my deep learning notes, rewritten the way I wish someone had explained it to me. It starts at a single neuron and ends at U-Net, because that's the order things clicked.

## A bit of history first

AI is the broad idea of machines doing things that normally need human intelligence: recognizing speech, making decisions, translating. Alan Turing was already poking at this in the mid-20th century with the Turing Test.

Machine learning showed up in the 1950s and 60s. The difference from normal programming is that you stop writing explicit instructions for every case. The algorithm finds patterns in data and uses them to make predictions.

Faster computers in the 80s and 90s gave us decision trees, SVMs and early neural networks. Then big data happened in the 2000s, compute got cheaper, and neural networks came back as deep learning.

Deep learning is just ML with networks that have a lot of layers. The moment everyone paid attention was 2012, when a CNN won the ImageNet competition with accuracy nobody had seen before. After that it took over computer vision, NLP, speech recognition and game playing. The big trick is that deep networks learn hierarchical features on their own instead of you hand-designing them.

## One neuron

The whole field is built on something embarrassingly simple. A neuron (or perceptron) takes inputs, multiplies each by a weight, adds a bias, and pushes the result through an activation function.

$$
y = \sigma\left(\sum_{i=1}^{n} w_i \cdot x_i + b\right)
$$

Where $ \sigma(\cdot) $ is the activation function.

That $ \sigma $ is the important part. Without it, stacking layers gets you nothing, because a pile of linear functions is still one linear function. The non-linearity is what lets the network learn complicated stuff.

The activation functions you'll actually see:

- Sigmoid squashes everything into (0, 1). Fine for binary classification outputs.
  $$
  \sigma(x) = \frac{1}{1 + e^{-x}}
  $$
- Tanh does the same into (-1, 1). It's centered at zero, so people usually prefer it over sigmoid.
  $$
  \tanh(x) = \frac{e^x - e^{-x}}{e^x + e^{-x}}
  $$
- ReLU just zeroes out negatives. It's the default in hidden layers because it's cheap and works.
  $$
  \text{ReLU}(x) = \max(0, x)
  $$
- Leaky ReLU lets a small slope through for negative inputs, so neurons don't get stuck at zero forever ("dead neurons").
  $$
  \text{Leaky ReLU}(x) = \begin{cases} 
  x & \text{if } x > 0 \\
  \alpha x & \text{if } x \leq 0
  \end{cases}
  $$
  Here $ \alpha $ is a small constant like 0.01.

## Layers, loss, and nudging weights

Put neurons in layers: an input layer, some hidden layers, an output layer. Data flows straight through from input to output with no loops, and that's a feedforward network. One or two hidden layers is "shallow". More than that is "deep". That's literally where the name comes from.

To train it you need a loss function, a number that says how wrong the predictions are. For regression it's usually mean squared error:

$$
\text{MSE} = \frac{1}{n} \sum_{i=1}^{n} (y_i - \hat{y}_i)^2
$$

For classification it's cross-entropy:

$$
\text{Cross-Entropy} = -\sum_{i=1}^{n} y_i \log(\hat{y}_i)
$$

Then gradient descent moves every weight a little bit in the direction that lowers the loss:

$$
w = w - \eta \cdot \frac{\partial L}{\partial w}
$$

$ \eta $ is the learning rate. Too big and you overshoot, too small and you wait forever.

You can update after every single example (SGD), after small batches (mini-batch, which is what everyone does), or use Adam, which adjusts the learning rate on its own. If in doubt, use Adam and move on with your life.

Backpropagation is how you get those gradients. Forward pass, compute the loss, use the chain rule to work out how much each weight contributed, update. Repeat a few thousand times.

## Why images needed CNNs

If you feed an image into a plain fully connected network, every pixel is its own input. A small image already means a ridiculous number of weights, the model overfits, and it has no idea that neighbouring pixels are related.

CNNs fix this with three ideas: share weights across the image, only look at local patches, and stack layers so features build on each other. Edges become textures, textures become shapes, shapes become "that's a cat".

### Convolution

A filter (kernel) is a small matrix you slide across the image. At each position you take the dot product between the filter and the patch under it. The output is a feature map.

$$
S(i, j) = (I * K)(i, j) = \sum_{m=1}^{h} \sum_{n=1}^{w} I(i+m-1, j+n-1) \cdot K(m, n)
$$

The values in the filter are learned. This one, for example, lights up on vertical edges because it measures the intensity difference between the left and right side:

$$
\text{Filter} = \begin{bmatrix} 
-1 & 0 & 1 \\
-2 & 0 & 2 \\
-1 & 0 & 1 
\end{bmatrix}
$$

What made this click for me: a CNN learns hundreds of filters like that by itself, and you never tell it what an edge is.

Two knobs control the output size. Stride is how many pixels the filter jumps each step. Stride 2 roughly halves the output. Padding adds zeros around the border. "Valid" means no padding, so the output shrinks. "Same" pads just enough to keep the size. The formula I always end up looking up again:

$$
S_{\text{height}} = \frac{H - h + 2p}{s} + 1
$$
$$
S_{\text{width}} = \frac{W - w + 2p}{s} + 1
$$

### Pooling

Pooling shrinks feature maps. Max pooling keeps the biggest value in each window:

$$
S(i, j) = \max_{(m, n) \in R(i, j)} I(m, n)
$$

Average pooling takes the mean instead, which is gentler:

$$
S(i, j) = \frac{1}{p^2} \sum_{(m, n) \in R(i, j)} I(m, n)
$$

Either way you get less compute and a bit of tolerance for the object shifting a few pixels.

### The end of the network

After the conv and pool layers you flatten everything into a 1D vector and pass it through normal fully connected layers, $ y = W \cdot x + b $. The last layer for classification is softmax, which turns raw scores into probabilities that add up to 1:

$$
\text{Softmax}(z_i) = \frac{e^{z_i}}{\sum_j e^{z_j}}
$$

A small CNN for 32×32 colour images ends up looking like this: two rounds of (3×3 conv, ReLU, 2×2 max pool) with 32 and then 64 filters, flatten, a 128-neuron dense layer, softmax. Learn that shape and most other architectures start looking like variations of it.

## The classic CNNs

LeNet, from Yann LeCun in the late 80s, read handwritten digits on 28×28 grayscale images. Two conv layers with average pooling, dense layers of 120 and 84, and 10 outputs. Tiny by today's standards.

AlexNet (Krizhevsky, Sutskever, Hinton) is the 2012 ImageNet winner. Eight layers, ReLU to speed up training, dropout against overfitting, data augmentation to fake a bigger dataset, 1000 output classes. This is the one that made everyone switch to CNNs.

VGGNet from Oxford went deep (16 or 19 layers) using only small 3×3 filters in repeated blocks. Very clean design, very accurate, very expensive to run.

## Training without overfitting

Deep models memorize if you let them. The usual fixes:

- Data augmentation: random rotations, shifts, zooms and flips, so the network sees the same thing many ways.
- Dropout: randomly zero some neurons during training so the network can't lean on any single one.
- L2 regularization: penalize big weights in the loss.
- Batch normalization: normalize each layer's outputs to zero mean and unit variance. Training gets more stable and faster.

The other big problem with going deeper is vanishing or exploding gradients. By the time the gradient gets back to the early layers it's either nothing or huge, and the network stops learning. ResNet's answer is residual connections, which let very deep networks actually train. Transformers went another way and used self-attention to handle long-range dependencies, and they parallelize much better than RNNs. Both deserve their own post.

## What CNNs end up doing

Classification is the obvious one, but CNNs are the backbone of most vision work. YOLO splits an image into a grid and predicts boxes and classes per cell in one pass. R-CNN proposes regions and classifies each one. Mask R-CNN extends Faster R-CNN to also predict a mask per object. Neural style transfer mixes the content of one image with the style of another, and GANs use CNNs to generate images from noise.

They still have issues. They need serious compute, it's hard to explain why they decided what they decided, and tiny changes to an input can fool them completely (adversarial attacks). Vision Transformers, which run self-attention on image patches, are one attempt to do better.

## U-Net

Segmentation means classifying every pixel, not the whole image. Semantic segmentation labels each pixel as road, car, pedestrian and so on. Instance segmentation also tells car #1 from car #2.

U-Net came out in 2015 from Olaf Ronneberger, Philipp Fischer and Thomas Brox, in "U-Net: Convolutional Networks for Biomedical Image Segmentation". Older approaches like FCNs struggled to get fine details right. U-Net works with little training data and outputs a map at the same resolution as the input.

The name is the architecture. Draw it and it's a U.

### Going down

The left side is the encoder. Conv layers with ReLU, then 2×2 max pooling that halves the size, again and again. A 256×256×3 image might go through 64 filters to become 256×256×64, then pooling makes it 128×128×64. Each step down, the image gets smaller and the features get more abstract. By the bottom the network knows what's in the image but has mostly lost where.

### Coming back up

The right side is the decoder. Each step upsamples by 2 (128×128×128 becomes 256×256×128) and runs more convolutions.

The part that makes U-Net work is the skip connections. At each level, the decoder grabs the encoder's feature map of the same size and concatenates it:

$$
X_{\text{combined}} = \text{Concat}(X_{\text{encoder}}, X_{\text{decoder}})
$$

So 256×256×128 from below plus 256×256×128 from the encoder gives 256×256×256. The deep layers know what the object is and the early layers still know exactly where the edges were. Put them together and the boundaries come out sharp. That was my "oh, that's clever" moment.

At the very end a 1×1 convolution squashes the channels down to the number of classes. For binary segmentation that's one channel with a sigmoid, so each pixel gets a foreground probability.

### Training it

Binary cross-entropy per pixel is the default:

$$
L_{\text{BCE}} = - \left[ y \cdot \log(p) + (1 - y) \cdot \log(1 - p) \right]
$$

The catch is that in a lot of segmentation data, the thing you care about is a tiny fraction of the pixels. A tumour in a big scan, say. BCE happily learns to predict "background" everywhere. Dice loss looks at overlap between prediction and ground truth instead, so it doesn't fall for that:

$$
L_{\text{Dice}} = 1 - \frac{2 \cdot \sum_i p_i y_i}{\sum_i p_i + \sum_i y_i}
$$

Because datasets are often small, augmentation matters a lot here. Elastic deformation, where you randomly warp the image, is the U-Net specific one on top of the usual rotation, scaling and flips. Add a learning rate schedule that lowers the rate over time, and early stopping when validation loss stops improving.

### Where it's used

It was built for medical images (tumours in MRI and CT, cells in microscopy, organs for treatment planning) and that's still where it shines. People also use it to segment land cover and water in satellite images, lanes and pedestrians in driving scenes, crops in aerial photos, and clothing in product photos for virtual try-ons.

There are variants too. 3D U-Net swaps in 3D convolutions for volumetric data like MRI scans. Attention U-Net adds attention gates so it focuses on relevant regions, which helps when the target is small or looks a lot like the background. U-Net++ adds dense skip connections between encoder and decoder, which helps when training data is limited.

If a friend asked me how to learn this, I'd tell them to draw the U on paper before reading any code. Encoder down the left, decoder up the right, arrows across for the skips. Everything else is details.
