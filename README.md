# 🖱️ Ad Click Prediction: QM 571 Final Project

![Python](https://img.shields.io/badge/Python-3.x-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-models-F7931E?logo=scikitlearn&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras%20DNN-FF6F00?logo=tensorflow&logoColor=white)
![Colab](https://img.shields.io/badge/Run%20in-Google%20Colab-F9AB00?logo=googlecolab&logoColor=white)
![Metric](https://img.shields.io/badge/Metric-ROC--AUC-blueviolet)
![CV AUC](https://img.shields.io/badge/5--fold%20CV%20AUC-0.799-success)
![Kaggle](https://img.shields.io/badge/Kaggle%20public-0.831%20%F0%9F%A5%87-orange)
![License](https://img.shields.io/badge/License-MIT-green)

> **In one sentence:** we taught a computer to guess *how likely* a person is to click an online ad, using clues about the person, the ad, the website and the device.

This is our team's final project for **QM 571 Data Mining** at **Purdue University** (Fall 2026), run as a private in-class Kaggle competition.

---

## ⚡ Results at a glance

![Our AUC journey](images/auc_journey.png)

| | |
|---|---|
| 🎯 **Task** | Predict the probability that an ad impression gets clicked |
| 📦 **Data** | 60,000 training rows (809 clicks = 1.35%) · 20,000 test rows · 34 clues |
| 📏 **Metric** | ROC-AUC (how well we rank clicks above non-clicks) |
| 🏆 **Final model** | Average of Gradient Boosting + HistGradientBoosting + Logistic Regression + Random Forest |
| 📈 **Final score** | **0.799 AUC** (5-fold CV) · **0.831 on the Kaggle public leaderboard (#1)** |
| 🔑 **Biggest win** | `max_features='sqrt'` in Gradient Boosting (+0.008) |
| 🧠 **Biggest lesson** | One 70/30 split can lie by ±0.01. Cross-validation tells the truth. |

---

## 📚 Table of Contents

1. [The problem, explained like you're 5](#-1-the-problem-explained-like-youre-5)
2. [How we are graded: ROC-AUC](#-2-how-we-are-graded-roc-auc)
3. [The data](#-3-the-data)
4. [What the data told us](#-4-what-the-data-told-us-exploration)
5. [The big picture: how the code flows](#%EF%B8%8F-5-the-big-picture-how-the-code-flows)
6. [Step by step](#-6-step-by-step)
   - [Part I: Load and explore](#part-i-load-and-explore)
   - [Part II: Clean the data](#part-ii-clean-the-data-preprocessing)
   - [Part III: Split the data](#part-iii-split-the-data-train-vs-validation)
   - [Models 1–5: Train the models](#models-15-training-the-models)
   - [Deep dive: how the DNN learns (batches and epochs)](#-deep-dive-how-the-dnn-learns-batches-and-epochs)
   - [Part IV: Compare models](#part-iv-compare-the-models)
   - [Part V: First Kaggle submission](#part-v-first-kaggle-submission)
   - [Part VI: Improve (tune + average)](#part-vi-improve-tune--average--retrain)
   - [Part VII: Optimize Gradient Boosting](#part-vii-optimize-gradient-boosting)
   - [Part VIII: Final model with 5-fold cross-validation](#part-viii-final-model-with-5-fold-cross-validation-)
   - [Part IX: Final optimization with repeated cross-validation](#part-ix-final-optimization-with-repeated-cross-validation-)
7. [Results](#-7-results)
8. [What we learned](#-8-what-we-learned)
9. [How to run it yourself](#%EF%B8%8F-9-how-to-run-it-yourself)
10. [Repository structure](#%EF%B8%8F-10-repository-structure)
11. [Glossary: every fancy word explained](#-11-glossary-every-fancy-word-explained)
12. [Rules, data and license](#%EF%B8%8F-12-rules-data-and-license)

---

## 🧸 1. The problem, explained like you're 5

Imagine you have a lemonade stand 🍋 and you hang a poster in town. Most people walk past and **ignore** it. A few people **stop and look**. If you could guess **who** is likely to stop, you'd know where to hang your poster.

Websites have the same problem with ads:

```
  👤 A person opens a website
        │
        ▼
  🖼️ An ad is shown to them        ← this is called an "impression"
        │
        ├──► 🙈 They ignore it      → clicked = 0   (almost always!)
        │
        └──► 👆 They click it       → clicked = 1   (very rare)
```

**Our job:** for every ad shown, give a number between 0 and 1 that says how likely a click is.

| Our prediction | Meaning |
|---|---|
| `0.001` | "Almost surely no click" |
| `0.02` | "A bit more likely than normal" |
| `0.30` | "Quite likely to click!" |

This is called **binary classification**: there are only two answers (click or no click), and we predict the **probability** of the "click" answer.

---

## 🏆 2. How we are graded: ROC-AUC

### Why not just count how often we're right ("accuracy")?

Clicks are **super rare**. In our data, only **1.35%** of ads get clicked:

![Class balance](images/class_balance.png)

A lazy model that always says **"nobody will ever click"** is right **98.65%** of the time. That sounds amazing, but it's useless, because it never finds a single click. 🙃 So the competition uses a smarter score: **ROC-AUC** (or just **AUC**).

### AUC explained as a game 🎲

1. Pick **one ad that WAS clicked** 👆 and **one that was NOT** 🙈.
2. Ask the model: *"Which one is more likely to be clicked?"*
3. If it gives the clicked ad a **higher number**, the model wins that round ✅.

**AUC = the share of all such rounds the model wins.**

| AUC | What it means |
|---|---|
| **1.0** | Perfect: every click ranked above every non-click 🏆 |
| **0.8** | Wins 8 out of 10 rounds: good 👍 (← we're here) |
| **0.5** | Coin flip: learned nothing 🪙 |
| **< 0.5** | Worse than guessing: something is broken 🚨 |

> 💡 AUC only cares about the **order** (who gets the bigger number), not the exact values. That's why we submit **probabilities**, not 0/1 answers. The lazy "never click" model gets AUC = **0.5**, which exposes it as useless.

### Why it's called "Area Under the Curve"

To turn probabilities into yes/no, you pick a **threshold** (e.g. "above 0.05 = click"). Every threshold catches some real clicks (**True Positive Rate**) but also wrongly flags some non-clicks (**False Positive Rate**). Try **every** threshold and plot the two rates against each other, and you get the **ROC curve**:

![ROC curves](images/roc_curves.png)

- The more a curve bulges toward the **top-left**, the better the model.
- The grey diagonal is random guessing.
- The **area under** the curve is the AUC. It's exactly the same number as the pair game above, just a different way of seeing it.

---

## 📦 3. The data

The competition gives 3 files. They are **not** in this repo, because the competition rules don't allow sharing them. Download them from the Kaggle competition page.

| File | Rows | What's inside |
|---|---|---|
| `QM571_Train.csv` | 60,000 | 34 clues **+ the answer** (`clicked`) → we **learn** from this |
| `QM571_Test_X.csv` | 20,000 | 34 clues + `impression_id`, **no answer** → we **predict** these |
| `QM571_sample_submission.csv` | 20,000 | Example of the file format Kaggle wants |

### The 34 clues, grouped

```mermaid
mindmap
  root((One ad impression))
    👤 User
      user_spending_score
      user_age_band
      historical_engagement_score
      is_returning_visitor
      is_logged_in
      has_prior_ad_interaction
      user_distinct_advertisers_4w
      audience_segment_code
    🖼️ Ad and Campaign
      ad_format_code
      ad_placement_code
      ad_content_similarity_score
      bid_adjustment_score
      campaign_daily_budget
    🌐 Publisher and Traffic
      previous_publisher_tenure_days
      current_publisher_tenure_days
      publisher_impression_count_8w
      traffic_channel
      traffic_activity_score_6h / 24h / 4w
      geo_impression_count_4w
      is_organic_visitor
      is_cross_region_impression
    💻 Device and Session
      device_platform
      device_distinct_users_8w
      cookie_age_days
      session_elapsed_minutes
      is_persistent_session
      days_since_previous_visit
    🎲 Context scores
      creative_style_score
      page_layout_score
      publisher_context_score
      auction_context_score
      session_context_score
```

### Tricky things in the data

| Problem | Example | Why it's a problem |
|---|---|---|
| **Blank cells** | about 2–7% blank in most columns | Most models crash on blanks |
| **`-1` means "unknown"** | `cookie_age_days = -1` | The model would think "-1 days" is a real (tiny) number |
| **Text categories** | `device_platform = "linux"` | Models only understand numbers |
| **Different scales** | budget = 1000, score = 0.3 | Big numbers "shout louder" in some models |
| **Rare clicks** | 809 clicks out of 60,000 | Accuracy is misleading, and scores are noisy |

---

## 🔍 4. What the data told us (exploration)

Before building models, we looked at how each clue relates to clicking. Three discoveries shaped everything we did.

### Discovery 1: some clues matter much more than others

We scored each clue **on its own** with AUC. (0.5 = useless, higher = more useful.)

![Feature power](images/feature_power.png)

- **Strongest single clues:** ad placement, device platform, user age, historical engagement and current publisher tenure.
- **The 5 grey "context scores"** sit right at about 0.50, which is basically noise. We removed them from the final model.

### Discovery 2: clear patterns in who clicks

![Click rate insights](images/click_rate_insights.png)

| Pattern | Plain English |
|---|---|
| 📈 **Age** | Older users click much more: age band 70 clicks about 9× more often than age band 20. |
| 📍 **Placement** | Ads in placement **BA** get clicked about 4× more than in BB or BC. |
| 💻 **Device** | **Windows** users click the most, **Linux** users the least. |
| 🔁 **Advertisers seen** | Users who've seen **fewer** advertisers click **more**. People who see ads everywhere tune them out. |

### Discovery 3: "-1" is a clue, blank cells are not

![-1 vs blank](images/minus1_vs_blank.png)

- **Left:** when the previous tenure is `-1` (unknown), the click rate roughly **triples**. The error bars don't overlap, so this is real. ✅ **We keep a flag for `-1`.**
- **Right:** blank cells show small differences, but the error bars overlap everywhere. Blanks look like they were **deleted at random**. ❌ The 29 "was blank" flag columns carry no information, so the final model drops them.

> 🧪 **Error bars** show the range where the true click rate probably is. With only about 20–60 clicks among the blank rows of each column, the ranges are wide, so the differences could easily be luck.

---

## 🗺️ 5. The big picture: how the code flows

The whole notebook on one page:

```mermaid
flowchart TD
    A["📤 Part I<br/>Upload Train + Test"] --> B["🔍 Explore<br/>click rate, blanks, -1 codes"]
    B --> C["🧹 Part II: Clean<br/>-1 flags, fill blanks, one-hot"]
    C --> D["✂️ Part III: Split<br/>70% train / 30% validation"]
    D --> E["⚖️ Standardize numbers"]

    E --> M1["1️⃣ Logistic Regression"]
    D --> M2["2️⃣ Decision Tree"]
    D --> M3["3️⃣ Random Forest"]
    D --> M4["4️⃣ Gradient Boosting"]
    E --> M5["5️⃣ Deep Neural Network"]

    M1 & M2 & M3 & M4 & M5 --> F["📊 Part IV: Compare<br/>validation AUC + ROC"]
    F --> G["📥 Part V: First submissions"]
    F --> H["🚀 Part VI: Tune + average<br/>+ retrain on 100%"]
    H --> I["⚙️ Part VII: Grid search<br/>for Gradient Boosting"]
    I --> J["🏁 Part VIII: Ensemble<br/>chosen with 5-fold CV"]
    J --> J2["🔁 Part IX: + HistGradientBoosting<br/>checked with repeated CV"]
    J2 --> K["📄 submission_final_v2.csv<br/>→ Kaggle"]

    style J2 fill:#eb6834,color:#fff
    style K fill:#eb6834,color:#fff
```

> 🌳 **Tree models** (Decision Tree, Random Forest, Gradient Boosting) get **unscaled** numbers, because trees only ask "is it bigger or smaller than X?". **Logistic Regression and the DNN** get **scaled** numbers, because they multiply and add values.

---

## 🔬 6. Step by step

### Part I: Load and explore

1. Colab shows **upload button #1** → pick `QM571_Train.csv`.
2. **Upload button #2** → pick `QM571_Test_X.csv`.
3. The code **checks you picked the right files**: train must have `clicked`, and test must not.
4. We print the click rate and count the blanks and `-1`s in every column.

```mermaid
flowchart LR
    U1["💻 QM571_Train.csv"] -- "upload 1" --> T["🐼 train table<br/>60,000 rows"]
    U2["💻 QM571_Test_X.csv"] -- "upload 2" --> S["🐼 test table<br/>20,000 rows"]
    T --> CHK{"has 'clicked'?"}
    CHK -- yes --> OK["✅ continue"]
    CHK -- no --> ERR["❌ wrong file,<br/>re-upload"]
```

**Tools:** `files.upload()` (Colab's upload button) and `pd.read_csv()` (turns a CSV into a table).

---

### Part II: Clean the data (preprocessing)

Like **washing and chopping vegetables before cooking** 🥕🔪, models can only "eat" clean numbers.

```mermaid
flowchart LR
    R["🥔 Raw data<br/>blanks, -1s, text"] --> S1["Step 1<br/>-1 → blank<br/>+ 'unknown' flag"]
    S1 --> S2["Step 2<br/>fill blanks<br/>with the median"]
    S2 --> S3["Step 3<br/>text → 0/1 columns<br/>(one-hot)"]
    S3 --> C["🥗 Clean data<br/>all numbers, no blanks"]
```

#### Step 1: `-1` → "unknown" + a flag

| cookie_age_days (before) | → | cookie_age_days (after) | cookie_age_days_missing (new!) |
|---|---|---|---|
| 28 | | 28 | 0 |
| **-1** | | *(blank, filled in Step 2)* | **1** |
| 400 | | 400 | 0 |

Done for the 5 columns where `-1` means unknown. The flag lets the model use the fact that the value was unknown, and Discovery 3 showed that's a strong clue.

#### Step 2: fill blanks with the median

The **median** is the middle value when you line the numbers up in order:

```
Values:   2    5   [blank]   7   100
Sorted:   2    5    7   100          → median of the known values = (5 + 7) / 2 = 6
Filled:   2    5    6    7   100
```

> Why the median and not the average? One giant value (100) drags the average way up but barely moves the median.
> We use the median from the **training** rows only, so no information "leaks" from the test data.

#### Step 3: one-hot encoding (text → numbers)

We can't say linux = 1, windows = 2, mac = 3, because the model would think mac is "bigger" than linux. Instead, each category gets its own 0/1 column:

| device_platform | → | is_linux | is_windows | is_macintosh |
|---|---|---|---|---|
| linux | | 1 | 0 | 0 |
| windows | | 0 | 1 | 0 |
| macintosh | | 0 | 0 | 1 |

This is done for all 5 category columns. Train and test are cleaned **together**, so they end up with the exact same columns.

---

### Part III: Split the data (train vs. validation)

If a student studies the **exact exam questions**, a perfect score proves nothing. 📝 So we **hide 30%** of the training rows and use them as a **practice exam**:

```mermaid
pie showData
    title 60,000 training rows
    "Train: model studies these (42,000)" : 42000
    "Validation: practice exam (18,000)" : 18000
```

- `stratify=y` keeps the same click rate (1.35%) in both parts, so the exam is fair.
- `random_state=42` gives the same split every time you run it (reproducible).

#### Standardizing (same scale for every number)

```
new value = (old value − column average) ÷ column standard deviation
```

| | budget (before) | budget (after) |
|---|---|---|
| row 1 | 500 | −1.0 |
| row 2 | 1000 | 0.0 |
| row 3 | 1500 | +1.0 |

Now "budget = 1000" and "score = 0.3" speak at the same volume. The scaler learns the average and spread from the **training part only**.

---

### Models 1–5: Training the models

**"Training"** = the model looks at the clues **and** answers of the training rows and adjusts itself until its guesses match the answers as well as possible.

```mermaid
flowchart LR
    X["🔢 Clues"] --> M["🤖 Model"]
    M --> P["🎯 Guesses"]
    Y["✅ True answers"] --> L{"How wrong?"}
    P --> L
    L -- "adjust" --> M
```

We tried **5 different "experts"** and compared them.

---

#### 1️⃣ Logistic Regression: the simple baseline

Give every clue a **weight**, add everything up, then squash the total into 0…1:

```
score = w1 × age + w2 × placement_BA + w3 × engagement + ... + b
probability = sigmoid(score)
```

```
 sigmoid:  very negative → ~0      0 → 0.5      very positive → ~1

 1.0 ┤                     ___________
     │                   /
 0.5 ┤ - - - - - - - - -/
     │                 /
 0.0 ┤_______________/
      ───────────────┼─────────────────► score
```

- ✅ Fast, simple, explainable. It scored **0.785**, surprisingly close to the fancy models!
- `C=0.01` (strong **regularization**) keeps the weights small so it doesn't overreact to noise.

---

#### 2️⃣ Decision Tree: a game of 20 questions

*(Illustration only. The real tree picks its own questions.)*

```mermaid
flowchart TD
    Q1{"Placement = BA?"} -- yes --> Q2{"Age ≥ 50?"}
    Q1 -- no --> Q3{"Windows device?"}
    Q2 -- yes --> L1["🍃 high click chance"]
    Q2 -- no --> L2["🍃 medium"]
    Q3 -- yes --> L3["🍃 medium"]
    Q3 -- no --> L4["🍃 low"]
```

- **`max_depth`** = the most questions in a row. Too few → too simple. Too many → memorizes the training data.
- The notebook **tries depths 3–10** and keeps the best.
- A single tree was our **weakest** tree model (~0.72): one opinion isn't very reliable.

---

#### 3️⃣ Random Forest: ask 500 trees, average the answers 🌳🌳🌳

```mermaid
flowchart TD
    D["📊 Training data"] --> B1["🎲 random sample 1"] --> T1["🌳 Tree 1: 1%"]
    D --> B2["🎲 random sample 2"] --> T2["🌳 Tree 2: 3%"]
    D --> B3["🎲 ..."] --> T3["🌳 ..."]
    D --> B4["🎲 random sample 500"] --> T4["🌳 Tree 500: 2%"]
    T1 & T2 & T3 & T4 --> AVG["➗ average = final probability"]
```

- Every tree sees a **random sample of rows** and, at each question, a **random subset of clues** (`max_features='sqrt'`).
- One tree can be wrong, but a crowd of 500 is steady. It scored **0.787**.
- `min_samples_leaf=50`: every leaf needs at least 50 rows, so the trees don't make rules out of 1–2 weird examples.

---

#### 4️⃣ Gradient Boosting: trees that fix each other's mistakes 🏆

```mermaid
flowchart LR
    T1["🌱 Tree 1<br/>rough guess"] --> E1["❌ leftover<br/>mistakes"] --> T2["🌱 Tree 2<br/>fixes some"] --> E2["❌ smaller<br/>mistakes"] --> T3["🌱 Tree 3"] --> D["..."] --> TN["🌱 Tree 875"]
    TN --> F["🎯 final = sum of all trees"]
```

Like a student who only re-studies the questions they got **wrong** on the last practice test. 📈

| Setting | First version | **Final version** | Meaning |
|---|---|---|---|
| `n_estimators` | 300 | **875** | how many small trees |
| `learning_rate` | 0.05 | **0.03** | how big a step each tree takes (smaller = more careful) |
| `max_depth` | 3 | **2** | how many questions per tree |
| `min_samples_leaf` | 1 | **50** | minimum rows per leaf |
| `max_features` | all | **`'sqrt'`** ⭐ | each split sees only a random √(clues) ≈ 7 of 55 |
| `subsample` | 0.8 | 0.8 | each tree learns from a random 80% of rows |

⭐ **`max_features='sqrt'` was our single biggest improvement.** When every split can only look at a few random clues, the trees become more varied and stop over-relying on the same few clues. Together they generalize better.

---

#### 5️⃣ Deep Neural Network (DNN): layers of tiny calculators 🧠

```mermaid
flowchart LR
    subgraph IN["Input<br/>(one value per clue)"]
        I1(("clue 1"))
        I2(("clue 2"))
        I3(("..."))
    end
    subgraph H1["Hidden layer 1<br/>128 neurons, relu"]
        A1(("●"))
        A2(("●"))
        A3(("..."))
    end
    subgraph H2["Hidden layer 2<br/>64 neurons, relu"]
        B1(("●"))
        B2(("●"))
        B3(("..."))
    end
    subgraph OUT["Output<br/>1 neuron, sigmoid"]
        O(("P(click)"))
    end
    I1 & I2 & I3 --> A1 & A2 & A3
    A1 & A2 & A3 --> B1 & B2 & B3
    B1 & B2 & B3 --> O
```

| Piece | What it does |
|---|---|
| **Neuron** | Multiplies its inputs by weights, adds them up, then applies an activation |
| `Dense(128, activation='relu')` | 128 neurons. **ReLU** keeps positives and turns negatives into 0, which lets the network learn curves |
| `Dense(1, activation='sigmoid')` | One final neuron that squashes the result into a probability (0…1) |
| `loss='binary_crossentropy'` | "How wrong am I?" for yes/no problems. Confident-and-wrong gets punished hardest |
| `optimizer=Adam(learning_rate)` | Nudges all the weights a little after every batch |

---

### 🎓 Deep dive: how the DNN learns (batches and epochs)

#### What's a batch? What's an epoch?

```
42,000 training rows,  batch_size = 200

 Epoch 1:  [batch 1: rows 1–200] → update  [batch 2: rows 201–400] → update  ...  [batch 210] → update
 Epoch 2:  [batch 1] → update  [batch 2] → update  ...  [batch 210] → update
 ...
```

| Word | Meaning | In our notebook |
|---|---|---|
| **Batch** | a small group of rows looked at before **one** weight update | 200 rows |
| **Epoch** | one full pass through **all** training rows | 42,000 ÷ 200 = **210 updates** (that's the `210/210` in the output!) |
| **Epochs** | how many full passes | e.g. `epochs=4` → 4 × 210 = 840 updates |

📖 **Textbook analogy:** a *batch* is reading 200 pages, then updating your notes. An *epoch* is reading the whole book once. `epochs=4` means reading the whole book 4 times.

> ❓ *"With batch 1000, do we skip data?"* **No!** Every epoch still uses **all** 42,000 rows. A bigger batch just means fewer, steadier updates per epoch: 42 instead of 210.

```mermaid
flowchart TD
    S["🎲 Start: random weights"] --> E["📖 Epoch: all 42,000 rows"]
    E --> BA["Take next batch (200 rows)"]
    BA --> FW["➡️ Forward: make guesses"]
    FW --> LO["📉 Loss: how wrong?"]
    LO --> BW["⬅️ Backward: nudge weights"]
    BW --> MORE{"more batches?"}
    MORE -- yes --> BA
    MORE -- no --> VAL["🧪 Check validation loss"]
    VAL --> EP{"more epochs?"}
    EP -- yes --> E
    EP -- no --> DONE["✅ Trained DNN"]
```

#### What happened when we trained too long: overfitting!

We trained for 41 epochs and watched both losses:

![DNN overfitting](images/dnn_overfitting.png)

- 🔵 **Training loss** kept falling almost to **0**: the network memorized the 42,000 training rows.
- 🟠 **Validation loss** was lowest at **epoch 4**, then climbed to **4× worse**.
- ➡️ After about 4 epochs, extra training only **memorized noise**. It's like memorizing the exact wording of the textbook instead of understanding it.

#### Tuning the DNN: 16 combinations

We tried every combination of layer sizes, batch size (200 / 1000) and learning rate (0.001 / 0.0005), each at its best epoch:

![DNN tuning](images/dnn_tuning.png)

- Tuning lifted the DNN from **0.677 → 0.770**. 🎉
- **Bigger batches needed more epochs** (e.g. 11 instead of 2), but the **total number of weight updates** came out about the same: 11 × 42 = 462 vs 2 × 210 = 420. Batch size changes the pace, not the destination.
- Even tuned, the DNN (0.77) stayed below the tree models (0.79+). **For table data like this, tree ensembles usually win.**

---

### Part IV: Compare the models

For each model we compute the **validation AUC** and draw ROC curves and a feature-importance chart.

| Model (first run, one 70/30 split) | Validation AUC |
|---|:--:|
| 🥇 Gradient Boosting | 0.804 |
| 🥈 Random Forest | 0.790 |
| 🥉 Logistic Regression | 0.785 |
| Decision Tree | 0.716 |
| DNN (untuned) | 0.677 |

> ⚠️ Later we found that this single split was **lucky**. See Part VIII.

---

### Part V: First Kaggle submission

```mermaid
flowchart LR
    T["🧪 Test data<br/>20,000 rows"] --> SC["⚖️ same cleaning<br/>+ same scaler"] --> MOD["🤖 trained model"] --> PR["🎯 probabilities"] --> CSV["📄 CSV"] --> KG["🏁 Kaggle"]
```

The file Kaggle wants:

```csv
impression_id,clicked
1,0.0098
2,0.0222
3,0.0171
...
```

---

### Part VI: Improve (tune + average + retrain)

```mermaid
flowchart TD
    A["🔧 Tune Gradient Boosting<br/>depth 2–5, find best # of trees"] --> D
    B["🔧 Tune Random Forest<br/>min_samples_leaf 5–100"] --> D
    D["🤝 Average the best models"] --> E{"best validation AUC?"}
    E --> F["🔁 Retrain on 100% of training data"] --> G["📥 improved submission"]
```

- **Tuning** = try several settings and keep the best.
- **`staged_predict_proba` trick:** one Gradient Boosting run shows the AUC after 1, 2, 3 … 800 trees, so we find the best number of trees without retraining again and again.
- **Retraining on 100%:** once the settings are chosen, the final model studies **all 60,000 rows**, not just 70%.

---

### Part VII: Optimize Gradient Boosting

A bigger **grid search**: every combination of `max_depth` (3, 4, 5) × `min_samples_leaf` (1, 20, 100) × `max_features` (all, sqrt) = **18 combinations**, then a smaller learning rate (0.02) with up to 2,500 trees, then an average of 5 models with different random seeds.

---

### Part VIII: Final model with 5-fold cross-validation ⭐

#### The problem we discovered

With only **809 clicks**, a 30% validation set holds only about **240 clicks**. Which rows land in it changes the AUC by about **±0.01**. Our first "0.804" was a **lucky split**. The same model's honest score is **0.788**.

#### The fix: 5-fold cross-validation

```mermaid
flowchart TD
    D["60,000 training rows<br/>cut into 5 equal parts"] --> R1 & R2 & R3 & R4 & R5
    R1["Round 1: 🟧⬜⬜⬜⬜<br/>test on part 1, train on 2–5"]
    R2["Round 2: ⬜🟧⬜⬜⬜<br/>test on part 2"]
    R3["Round 3: ⬜⬜🟧⬜⬜<br/>test on part 3"]
    R4["Round 4: ⬜⬜⬜🟧⬜<br/>test on part 4"]
    R5["Round 5: ⬜⬜⬜⬜🟧<br/>test on part 5"]
    R1 & R2 & R3 & R4 & R5 --> A["Every row tested exactly once<br/>→ one AUC over all 60,000 rows (all 809 clicks)"]
```

Every row gets to be in the "exam" exactly once, so the score uses **all 809 clicks** instead of about 240. That makes it much more trustworthy.

#### How many trees? Watching AUC as trees are added

![AUC vs number of trees](images/gb_trees.png)

- **Old settings** (grey): AUC peaks at about 0.790 around 290 trees, then **falls** to 0.781 by 800 trees as the extra trees overfit.
- **Final settings** (blue, `max_features='sqrt'`, depth 2): climbs higher (≈0.796) and stays flat for hundreds of trees, so it's much more stable. We use **875 trees**.

#### What we tested (5-fold CV AUC)

| Idea | CV AUC | Kept? |
|---|:--:|:--:|
| Notebook Gradient Boosting (baseline) | 0.788 | – |
| Drop 29 "was blank" flags + 5 context scores | 0.789 | ✅ (simpler, no loss) |
| **`max_features='sqrt'`, depth 2, 875 trees, lr 0.03** | **0.796** | ✅ ⭐ |
| New ratio features (traffic 6h/24h, etc.) | 0.794 | ❌ |
| Interaction features (age × spending, etc.) | 0.793 | ❌ |
| Category frequency features | 0.796 | ❌ (no gain) |
| Logistic Regression with binned features | 0.785 | ❌ (no gain) |
| **Average: 3 GB seeds + Logistic Regression + Random Forest** | **0.797** | ✅ **FINAL** |

#### The final ensemble

```mermaid
flowchart LR
    X["🧹 Clean data<br/>55 clues"] --> G1["🌱 GB seed 1"]
    X --> G2["🌱 GB seed 2"]
    X --> G3["🌱 GB seed 3"]
    X --> LR["📈 Logistic Regression"]
    X --> RF["🌳 Random Forest"]
    G1 & G2 & G3 --> GA["➗ GB average"]
    GA --> F["➗ Final = (GB + LR + RF) ÷ 3"]
    LR --> F
    RF --> F
    F --> S["📄 submission_final_ensemble.csv"]
    style F fill:#eb6834,color:#fff
    style S fill:#eb6834,color:#fff
```

**Why average?** Each model makes **different mistakes**. The trees catch complex patterns, and Logistic Regression catches smooth trends. Averaging cancels out some of each one's errors. It's like asking three doctors instead of one. 👩‍⚕️👨‍⚕️🧑‍⚕️

---

### Part IX: Final optimization with repeated cross-validation 🔁

The remaining ideas changed the AUC by only a few **thousandths**, which is smaller than the luck of a single 5-fold split. So we used **repeated cross-validation**: the whole 5-fold CV is run **3 times** with different shuffles, and an idea only counts if it wins **every time**.

```mermaid
flowchart LR
    A["Shuffle A<br/>5-fold CV"] --> M["➗ average the 3 scores"]
    B["Shuffle B<br/>5-fold CV"] --> M
    C["Shuffle C<br/>5-fold CV"] --> M
    M --> D{"wins in all<br/>3 shuffles?"}
    D -- yes --> K["✅ keep"]
    D -- no --> X["❌ probably luck"]
```

| Idea | Mean AUC (3 × 5-fold) | Verdict |
|---|:--:|:--:|
| Part VIII ensemble: GB + LR + RF | 0.7946 | baseline |
| Add the tuned DNN to the ensemble | 0.7932 | ❌ worse |
| 5 GB seeds instead of 3 | 0.7946 | ❌ no change |
| Tuned weights (e.g. 60% boosting / 10% LR / 20% RF / 10% DNN) | 0.7965 | ❌ same as equal weights, and riskier |
| **Add HistGradientBoosting: GB + HGB + LR + RF** | **0.7962** | ✅ **+0.0016 in all 3 shuffles** |

#### What is HistGradientBoosting (HGB)? 🪣

It's scikit-learn's **faster Gradient Boosting**. Before training, it sorts each number into at most 255 "buckets", like rounding every age into an age band, so each split is much quicker to find (about 4× faster for us). It can also **handle blank cells by itself**: at every question it learns whether blank rows should go left or right, so we **don't fill blanks with the median**.

Because it treats blanks differently from our other Gradient Boosting, it makes slightly **different mistakes**, which is exactly what helps an average.

```mermaid
flowchart LR
    X1["🧹 Data, blanks filled"] --> G["🌱 GB (3 seeds)"]
    X2["🧹 Data, blanks kept as NaN"] --> H["🪣 HGB (3 seeds)"]
    X1 --> LR["📈 Logistic Regression"]
    X1 --> RF["🌳 Random Forest"]
    G & H & LR & RF --> F["➗ Final = average of 4"]
    F --> S["📄 submission_final_v2.csv"]
    style F fill:#eb6834,color:#fff
    style S fill:#eb6834,color:#fff
```

**Result on our main 5-fold split: 0.7986 AUC**, our best model.

---

## 📈 7. Results

### Final models, compared fairly (5-fold CV)

![Model comparison](images/model_comparison.png)

| Model | 5-fold CV AUC |
|---|:--:|
| 🏆 **Final v2 (GB + HGB + LR + RF)** | **0.799** |
| Part VIII ensemble (GB + LR + RF) | 0.797 |
| HistGradientBoosting (3 seeds) | 0.797 |
| Gradient Boosting (3 seeds, `sqrt` features) | 0.795 |
| Random Forest (`min_samples_leaf=50`) | 0.787 |
| Logistic Regression (`C=0.01`) | 0.785 |
| DNN (tuned, single split) | ~0.770 |
| Decision Tree (single split) | ~0.716 |

### Kaggle leaderboard

| Submission | Public score | Private score |
|---|:--:|:--:|
| `submission_final_v2.csv` (Part IX) | *fill in* | *revealed after close* |
| `submission_final_ensemble.csv` (Part VIII) | **0.83087** (#1 when submitted) | *revealed after close* |
| First Gradient Boosting submission | 0.82165 | *revealed after close* |

> 📝 The public scores (0.82–0.83) are higher than our CV (0.79–0.80) for **every** team. The public slice is small (roughly 100–150 clicks) and seems to be an "easy" slice. What matters: our CV predicted **+0.009** from the Part VIII changes, and the leaderboard went up by **+0.009** (0.82165 → 0.83087). The private leaderboard decides the final ranking.

---

## 💡 8. What we learned

1. **Accuracy is a trap with rare events.** "Never click" is 98.65% accurate and totally useless. AUC tells the truth.
2. **One split can lie.** With 809 clicks, a single 70/30 split swung our score by about 0.016 (0.804 vs 0.788). **5-fold cross-validation** fixed that.
3. **Look at the data first.** `-1` turned out to be a strong clue, while blank cells were random noise. We kept one and dropped the other.
4. **Randomness helps trees.** `max_features='sqrt'` (letting each split see only a few random clues) was the biggest single gain.
5. **More training ≠ better.** The DNN was best after about 4 epochs. After that it memorized, and validation loss got 4× worse.
6. **Tree ensembles win on table data.** Gradient Boosting > Random Forest > Logistic Regression > DNN > single tree.
7. **Simple models are strong baselines.** Logistic Regression reached 0.785, only 0.01 behind the best.
8. **Repeat your checks when differences are tiny.** Repeated CV (3 × 5-fold) showed which small gains were real (HistGradientBoosting: +0.0016 in every repeat) and which were luck (the DNN in the ensemble, weighted averages, more seeds).
9. **There's a ceiling.** Many extra features and settings all landed around 0.79–0.80. Some clicks are simply random, and no model can predict luck.

---

## ▶️ 9. How to run it yourself

**You need:** a Google account and the competition CSVs. Nothing to install.

1. **Download the data:** Kaggle competition → **Data** tab → **Download All** → unzip.
   ⚠️ Don't open and re-save the CSVs in Numbers or Excel. Keep them as `.csv`.
2. **Open the notebook in Colab:** [colab.research.google.com](https://colab.research.google.com) → **File → Upload notebook** → `QM571_Click_Prediction.ipynb`.
3. **Runtime → Run all.**
4. **Upload button 1** → `QM571_Train.csv`. **Upload button 2** → `QM571_Test_X.csv`.
5. Wait ☕:

| Part | Time (roughly) |
|---|---|
| Parts I–V | 5–10 min |
| Part VI | 10–20 min |
| Part VII (optional, slow) | 30–60 min |
| Part VIII (ensemble) | ~15 min |
| **Part IX (final model)** | **~5 min** |

6. The submission CSVs **download automatically**. Allow multiple downloads if your browser asks.
7. **Kaggle → Submit Prediction** → upload `submission_final_v2.csv` → add a description → **Submit**.

**Libraries** (all pre-installed in Colab): `pandas`, `numpy`, `matplotlib`, `scikit-learn`, `tensorflow`.

**Reproducibility:** every random step uses a fixed seed (`random_state=42`, seeds 1–3, `tf.random.set_seed`), so re-running gives the same results.

---

## 🗂️ 10. Repository structure

```
📁 qm571-ad-click-prediction/
├── 📓 QM571_Click_Prediction.ipynb   ← the whole project (run in Colab)
├── 📄 README.md                      ← you are here
├── 📄 LICENSE                        ← MIT (our code only)
├── 📄 .gitignore                     ← keeps data & submissions out of git
└── 🖼️ images/                        ← charts used in this README
    ├── auc_journey.png
    ├── class_balance.png
    ├── roc_curves.png
    ├── feature_power.png
    ├── click_rate_insights.png
    ├── minus1_vs_blank.png
    ├── dnn_overfitting.png
    ├── dnn_tuning.png
    ├── gb_trees.png
    └── model_comparison.png
```

---

## 📖 11. Glossary: every fancy word explained

| Word | Simple meaning |
|---|---|
| **Impression** | One time an ad was shown to someone |
| **Clue / feature / predictor** | A column of information used to make the guess |
| **Target** | What we want to predict (`clicked`) |
| **Binary classification** | Predicting one of two answers (1/0) |
| **Probability** | A number from 0 to 1 for how likely something is |
| **Imbalanced data** | One answer is much rarer (clicks = 1.35%) |
| **Missing value / blank / NaN** | An empty cell |
| **Median** | The middle value when numbers are sorted |
| **One-hot encoding** | Turning a category into separate 0/1 columns |
| **Standardizing / scaling** | Rescaling so each column has average 0 and spread 1 |
| **Training set** | Rows the model learns from |
| **Validation set** | Hidden rows used as a practice exam |
| **Test set** | Rows with no answers, which we predict for Kaggle |
| **Repeated cross-validation** | Doing 5-fold CV several times with different shuffles and averaging, to separate real gains from luck |
| **HistGradientBoosting** | A faster Gradient Boosting that bins numbers into up to 255 groups and handles blank cells by itself |
| **Cross-validation (5-fold)** | Split the data into 5 parts, test on each part once, and combine: a fairer score |
| **Overfitting** | Memorizing the training data instead of learning general patterns |
| **Underfitting** | Too simple to learn the pattern |
| **Hyperparameter** | A setting **we** choose (e.g. `max_depth`) |
| **Tuning / grid search** | Trying many hyperparameter combinations and keeping the best |
| **Regularization** (`C` in LR) | Holding the model back so it doesn't overreact to noise |
| **Ensemble / averaging** | Combining several models' predictions |
| **Seed / random_state** | A number that fixes the randomness so results repeat |
| **`max_features='sqrt'`** | Each split may only look at √(number of clues) random clues |
| **Learning rate** | How big a step the model takes each update. Small = careful but slow |
| **Neuron** | A tiny calculator: weights × inputs, add, activation |
| **ReLU / sigmoid** | Activations: ReLU turns negatives into 0; sigmoid squashes into 0–1 |
| **Loss** | A score for how wrong the model is (lower = better) |
| **Batch** | Rows processed before one weight update |
| **Epoch** | One full pass through all training rows |
| **ROC curve** | Clicks caught vs false alarms, at every threshold |
| **AUC** | Area under the ROC curve = the chance a random click is ranked above a random non-click |
| **Error bar / 95% range** | Where the true value probably lies. Wide bars = not much data |
| **Public / Private leaderboard** | Kaggle scores on two hidden halves of the test set. **Private** decides the final ranking |

---

## ⚖️ 12. Rules, data and license

- **Data:** the competition data is **not included**. It's covered by the competition rules. Download it from the Kaggle competition page.
- **Charts:** the images show only summary statistics (click rates, AUCs), not raw data rows.
- **Code sharing:** this repo stays **private to our team** until the competition ends, as the competition rules require.
- **Academic integrity:** all modeling uses only the provided training data, with no external data and no attempts to recover test labels.
- **License:** our code is released under the **MIT License**. It covers our code only, not the competition data or course materials.

---

<p align="center">
Made with ☕ and 📊 by <b>[Team name]</b>: [Member 1] · [Member 2] · [Member 3]<br/>
Purdue University · MSBAIM · QM 571 Data Mining · Fall 2026
</p>
