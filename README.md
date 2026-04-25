# Assignment 2: Decision Tree Classification

## Overview
This assignment implements the ID3 algorithm to build a decision tree for predicting computer purchases based on customer attributes.

## Dataset
The dataset contains 14 samples with the following attributes:

| Age | Income | Student | Credit_Rating | Buys_Computer |
|-----|--------|---------|---------------|---------------|
| <=30 | high | no | fair | no |
| <=30 | high | no | excellent | no |
| 31...40 | high | no | fair | yes |
| >40 | medium | no | fair | yes |
| >40 | low | yes | fair | yes |
| >40 | low | yes | excellent | no |
| 31...40 | low | yes | excellent | yes |
| <=30 | medium | no | fair | no |
| <=30 | low | yes | fair | yes |
| >40 | medium | yes | fair | yes |
| <=30 | medium | yes | excellent | yes |
| 31...40 | medium | no | excellent | yes |
| 31...40 | high | yes | fair | yes |
| >40 | medium | no | excellent | no |

**Target Variable**: `buys_computer` (yes/no)

## Step-by-Step Solution

### Step 1: Calculate Initial Entropy

**Formula**: Entropy(S) = -Σ p(i) * log₂(p(i))

**Calculation**:
- Total samples = 14
- Yes samples = 9
- No samples = 5
- P(Yes) = 9/14 = 0.643
- P(No) = 5/14 = 0.357

**Entropy** = -(0.643 × log₂0.643) - (0.357 × log₂0.357) = **0.9403**

### Step 2: Calculate Information Gain for Each Attribute

#### Age Attribute
| Age Value | Samples | Yes | No | Entropy | Weight | Weighted Entropy |
|-----------|---------|-----|----|---------|--------|------------------|
| <=30 | 5 | 2 | 3 | 0.9710 | 5/14 = 0.357 | 0.3468 |
| 31...40 | 4 | 4 | 0 | 0.0000 | 4/14 = 0.286 | 0.0000 |
| >40 | 5 | 3 | 2 | 0.9710 | 5/14 = 0.357 | 0.3468 |

**Information Gain(Age)** = 0.9403 - (0.3468 + 0.0000 + 0.3468) = **0.2467**

#### Income Attribute
| Income Value | Samples | Yes | No | Entropy | Weight | Weighted Entropy |
|--------------|---------|-----|----|---------|--------|------------------|
| high | 4 | 2 | 2 | 1.0000 | 4/14 = 0.286 | 0.2857 |
| medium | 6 | 4 | 2 | 0.9183 | 6/14 = 0.429 | 0.3936 |
| low | 4 | 3 | 1 | 0.8113 | 4/14 = 0.286 | 0.2318 |

**Information Gain(Income)** = 0.9403 - (0.2857 + 0.3936 + 0.2318) = **0.0292**

#### Student Attribute
| Student Value | Samples | Yes | No | Entropy | Weight | Weighted Entropy |
|---------------|---------|-----|----|---------|--------|------------------|
| no | 7 | 3 | 4 | 0.9852 | 7/14 = 0.500 | 0.4926 |
| yes | 7 | 6 | 1 | 0.5917 | 7/14 = 0.500 | 0.2958 |

**Information Gain(Student)** = 0.9403 - (0.4926 + 0.2958) = **0.1518**

#### Credit_Rating Attribute
| Credit_Rating Value | Samples | Yes | No | Entropy | Weight | Weighted Entropy |
|---------------------|---------|-----|----|---------|--------|------------------|
| fair | 8 | 6 | 2 | 0.8113 | 8/14 = 0.571 | 0.4636 |
| excellent | 6 | 3 | 3 | 1.0000 | 6/14 = 0.429 | 0.4286 |

**Information Gain(Credit_Rating)** = 0.9403 - (0.4636 + 0.4286) = **0.0481**

### Step 3: Information Gain Summary Table

| Attribute | Information Gain | Rank |
|-----------|------------------|------|
| **age** | **0.2467** | **1** |
| student | 0.1518 | 2 |
| credit_rating | 0.0481 | 3 |
| income | 0.0292 | 4 |

**Root Node Selection**: `age` (highest information gain)

### Step 4: Build Decision Tree

#### Root Level: Age
```
age
├── <=30 (5 samples: 2 yes, 3 no) → Need further splitting
├── 31...40 (4 samples: 4 yes, 0 no) → Leaf node: yes
└── >40 (5 samples: 3 yes, 2 no) → Need further splitting
```

#### Level 2: Splitting Mixed Nodes

**For age <=30 (5 samples):**
- Remaining attributes: income, student, credit_rating
- Best attribute: `student` (highest information gain)
- student=no → no (3 samples)
- student=yes → yes (2 samples)

**For age >40 (5 samples):**
- Remaining attributes: income, student, credit_rating  
- Best attribute: `credit_rating`
- credit_rating=fair → yes (3 samples)
- credit_rating=excellent → no (2 samples)

### Step 5: Final Decision Tree

```
age
├── <=30
│   ├── student = no → no
│   └── student = yes → yes
├── 31...40 → yes (pure node)
└── >40
    ├── credit_rating = fair → yes
    └── credit_rating = excellent → no
```

## Algorithm Implementation

### Key Functions
1. **`entropy(targets)`** - Calculate entropy of a dataset
2. **`information_gain(dataset, attribute_index, target_index)`** - Calculate information gain
3. **`build_tree_recursive(dataset, attributes, target_index)`** - Build decision tree recursively

### ID3 Algorithm Steps
1. Calculate entropy of the entire dataset
2. For each attribute, calculate information gain
3. Select attribute with highest information gain as root
4. Split dataset by attribute values
5. Recursively repeat for each subset
6. Stop when:
   - All samples belong to same class (pure node)
   - No more attributes available
   - Information gain is zero

## Testing Results

| Test Case | Age | Income | Student | Credit_Rating | Predicted | Actual | Result |
|-----------|-----|--------|---------|---------------|-----------|--------|--------|
| 1 | <=30 | high | no | fair | no | no | ✓ |
| 2 | 31...40 | medium | no | excellent | yes | yes | ✓ |
| 3 | >40 | low | yes | fair | yes | yes | ✓ |
| 4 | <=30 | medium | yes | excellent | yes | yes | ✓ |
| 5 | >40 | medium | no | excellent | no | no | ✓ |

**Accuracy**: 100% (5/5 correct predictions)

## Files Description

- **`assignment2_new_dataset.py`** - Basic analysis and calculations
- **`assignment2_complete_tree.py`** - Complete decision tree implementation with testing
- **`README.md`** - This documentation file

## Key Insights

1. **Age is the most important predictor** (highest information gain)
2. **Age 31-40 always buys computers** (perfect classification)
3. **Student status matters for younger customers** (age <=30)
4. **Credit rating matters for older customers** (age >40)
5. **Income is least important** (lowest information gain)

## Mathematical Formulas Used

### Entropy Formula
```
Entropy(S) = -Σ p(i) * log₂(p(i))
```

### Information Gain Formula
```
Gain(S, A) = Entropy(S) - Σ (|Sv|/|S|) * Entropy(Sv)
```

Where:
- S = dataset
- A = attribute
- Sv = subset of S where attribute A has value v
- |Sv| = number of samples in subset
- |S| = total number of samples

## Conclusion

The ID3 algorithm successfully created a decision tree that perfectly classifies the training data. The tree structure is intuitive and follows logical patterns:
- Middle-aged people (31-40) always buy computers
- Young people's decisions depend on student status
- Older people's decisions depend on credit rating

This demonstrates how decision trees can capture complex decision patterns in a simple, interpretable structure.
