# Deep Learning Visual Lab

An interactive, zero-backend Single Page Application (SPA) designed to help undergraduate Computer Science, AI/ML, and Engineering students visually explore core deep learning architectures—complete with live architecture diagrams, strict input validation, and step-by-step mathematical inspectors.

**Live Demo:** [https://tdhayanithi.github.io/deep-learning-visual-lab/](https://tdhayanithi.github.io/deep-learning-visual-lab/)

---

## Interactive Labs Included

### 1. Neural Network & Backpropagation Sandbox (`#nn`)
* **Architecture:** Interactive 2–2–1 Sigmoid neural network rendered as a live SVG graph with weight-proportional edges (positive vs. negative color coding).
* **Controls:** Sliders and validated numeric inputs for $x_1, x_2 \in [0, 1]$, target output $y \in \{0, 1\}$, and learning rate $\eta \in [0.01, 5.0]$.
* **Visuals & Math:** Step through a single forward pass, execute 1 backpropagation update, or animate 50 training steps while tracking real-time MSE loss on a canvas plot and inspecting exact gradient values ($\delta_{\text{out}}, \delta_{h1}, \delta_{h2}$).

### 2. Transformer Self-Attention Visualizer (`#transformer`)
* **Mechanism:** Implements Scaled Dot-Product Attention, $\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V$, using transparent 4D educational semantic embeddings ($d_k = 4$).
* **Controls:** Curated classroom disambiguation presets (e.g., pronoun resolution and homographs), custom sentence analyzer (2–10 words), $\sqrt{d_k}$ scaling toggle, and Softmax temperature slider.
* **Visuals & Math:** Click any token to highlight curved attention arcs, inspect the full $N \times N$ percentage heatmap matrix, and verify raw dot products, scaled scores, and Softmax probabilities summing to `100%`.

### 3. CNN Convolution & Max-Pooling Explorer (`#cnn`)
* **Pipeline:** Interactive $6 \times 6$ clickable pixel grid $\rightarrow$ editable $3 \times 3$ filter kernel (valid convolution, stride 1) $\rightarrow$ optional ReLU activation $\rightarrow$ $4 \times 4$ Feature Map $\rightarrow$ $2 \times 2$ Max-Pooling (stride 2).
* **Controls:** Pattern presets (Vertical Edge, Horizontal Edge, Cross, Diagonal, Blank), kernel presets (Prewitt Vertical/Horizontal, Sharpen, Laplacian Outline, Identity), step-by-step navigation, and **Auto-Scan** playback.
* **Visuals & Math:** Synchronized receptive field highlighting across input, feature map, and pooling quadrant alongside the exact cell-by-cell dot-product formula.

---

## Classroom-Ready Features

* **Built-in Teacher Guide:** Collapsible facilitation drawer outlining classroom talking points for each lab.
* **Guided "Try This" Challenges:** Hypothesis-driven mini-tasks embedded in every tab to encourage active inquiry over passive clicking.
* **Direct Tab Deep-Linking:** Share direct links to specific lectures using `#nn`, `#transformer`, or `#cnn`.
* **Dark & Light Themes:** High-contrast toggle suited for both dark lecture halls and bright classroom projectors.
* **Standard Input Validation:** Guards against `NaN`, out-of-range parameters, and invalid sentence lengths with clear inline alerts.
* **Privacy-First:** Runs 100% client-side in the browser—no login required, no backend server, and zero student data collected or stored.

---

## Project Structure

Built with vanilla HTML, CSS, and JavaScript with zero external libraries or build tools required:

```text
deep-learning-visual-lab/
├── index.html   # Semantic SPA layout, tabs, controls, and teacher guide
├── style.css    # Responsive CSS Grid, dark/light themes, and smooth transitions
├── app.js       # Math engines, SVG/Canvas rendering, and input validation
└── README.md    # Project documentation
