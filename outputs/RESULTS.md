# Evaluation and training results

Gold-test summaries are grouped by dataset. Expand a dataset for run details, timestamps, and metrics on their original scale. The Laptop 3-way training record dated 2026-09-14 is a smoke test.

## Laptop

| Checkpoint | Accuracy | Macro-F1 |
| --- | --- | --- |
| Laptop 3-way (gold test) | 41.54% | 30.92% |
| Laptop 4-way (gold test) | 80.12% | 57.96% |

<details>
<summary>Laptop run details and timestamps</summary>

### Laptop 3-way (gold test)

| Field | Value |
| --- | --- |
| dataset | laptop_3way |
| checkpoint | outputs/models/laptop_3way/best_model.pt |
| test_split | datasets/semeval14/laptops/3way/Laptops_Test_Gold_3way |
| num_sentences | 411 |

**overall**

| Field | Value |
| --- | --- |
| accuracy | 0.4153605015673981 |
| macro_f1 | 0.30922226542497705 |
| num_examples | 638 |
| loss | 1.0923426639884244 |

**neutral_only**

| Field | Value |
| --- | --- |
| accuracy | 0.03550295857988166 |
| num_examples | 169 |

**single_vs_multi**

| Item | accuracy | macro_f1 | num_examples |
| --- | --- | --- | --- |
| single | 0.39768339768339767 | 0.31024459429321743 | 259 |
| multi | 0.42744063324538256 | 0.3069912628110167 | 379 |

### Laptop 4-way (gold test)

| Field | Value |
| --- | --- |
| dataset | laptop_4way |

**overall**

| Field | Value |
| --- | --- |
| accuracy | 0.8012232415902141 |
| macro_f1 | 0.5796285192090613 |
| loss | 0.6723407813244395 |

**neutral_only**

| Field | Value |
| --- | --- |
| accuracy | 0.6153846153846154 |
| num_examples | 169 |

**single_vs_multi**

| Item | accuracy | macro_f1 |
| --- | --- | --- |
| single | 0.7894736842105263 | 0.557556618279398 |
| multi | 0.8092783505154639 | 0.5891825845215676 |

### Laptop 3way (training run)

| Field | Value |
| --- | --- |
| dataset | laptop_3way |
| model | microsoft/deberta-v3-base |
| best_dev_f1 | 0.32679738562091504 |
| timestamp | 2026-09-14T11:54:17.844308 |

**test_metrics**

| Field | Value |
| --- | --- |
| accuracy | 0.5185185185185185 |
| macro_f1 | 0.32679738562091504 |
| loss | 1.0140433311462402 |

### Laptop 4way (training run)

| Field | Value |
| --- | --- |
| dataset | laptop_4way |
| model | microsoft/deberta-v3-base |
| best_dev_f1 | 0.5796285192090613 |
| timestamp | 2026-09-27T16:29:50.333177 |

**test_metrics**

| Field | Value |
| --- | --- |
| accuracy | 0.8012232415902141 |
| macro_f1 | 0.5796285192090613 |
| loss | 0.6723407813244395 |

</details>

## Restaurant

| Checkpoint | Accuracy | Macro-F1 |
| --- | --- | --- |
| Restaurant 3-way (gold test) | 87.59% | 80.19% |
| Restaurant 4-way (gold test) | 86.51% | 73.59% |

<details>
<summary>Restaurant run details and timestamps</summary>

### Restaurant 3-way (gold test)

| Field | Value |
| --- | --- |
| dataset | restaurant_3way |

**overall**

| Field | Value |
| --- | --- |
| accuracy | 0.8758928571428571 |
| macro_f1 | 0.8018886354681816 |
| loss | 0.4015771751843491 |

**neutral_only**

| Field | Value |
| --- | --- |
| accuracy | 0.5510204081632653 |
| num_examples | 196 |

**single_vs_multi**

| Item | accuracy | macro_f1 |
| --- | --- | --- |
| single | 0.8982456140350877 | 0.8399798051793775 |
| multi | 0.8682634730538922 | 0.7887837217796836 |

### Restaurant 4-way (gold test)

| Field | Value |
| --- | --- |
| dataset | restaurant_4way |

**overall**

| Field | Value |
| --- | --- |
| accuracy | 0.8650793650793651 |
| macro_f1 | 0.7359253923639809 |
| loss | 0.41871479050697463 |

**neutral_only**

| Field | Value |
| --- | --- |
| accuracy | 0.5510204081632653 |
| num_examples | 196 |

**single_vs_multi**

| Item | accuracy | macro_f1 |
| --- | --- | --- |
| single | 0.8827586206896552 | 0.790423214882337 |
| multi | 0.8590047393364929 | 0.70255222198111 |

### Restaurant 3way (training run)

| Field | Value |
| --- | --- |
| dataset | restaurant_3way |
| model | microsoft/deberta-v3-base |
| best_dev_f1 | 0.8018886354681816 |
| timestamp | 2026-09-27T16:48:23.873605 |

**test_metrics**

| Field | Value |
| --- | --- |
| accuracy | 0.8758928571428571 |
| macro_f1 | 0.8018886354681816 |
| loss | 0.4015771751843491 |

### Restaurant 4way (training run)

| Field | Value |
| --- | --- |
| dataset | restaurant_4way |
| model | microsoft/deberta-v3-base |
| best_dev_f1 | 0.7359253923639809 |
| timestamp | 2026-09-27T17:02:34.465795 |

**test_metrics**

| Field | Value |
| --- | --- |
| accuracy | 0.8650793650793651 |
| macro_f1 | 0.7359253923639809 |
| loss | 0.41871479050697463 |

</details>

## Twitter

| Checkpoint | Accuracy | Macro-F1 |
| --- | --- | --- |
| Twitter 3-way (gold test) | 75.72% | 74.71% |

<details>
<summary>Twitter run details and timestamps</summary>

### Twitter 3-way (gold test)

| Field | Value |
| --- | --- |
| dataset | tweet |

**overall**

| Field | Value |
| --- | --- |
| accuracy | 0.7572254335260116 |
| macro_f1 | 0.7471048591933469 |
| loss | 1.0217605009675026 |

**neutral_only**

| Field | Value |
| --- | --- |
| accuracy | 0.791907514450867 |
| num_examples | 346 |

### Tweet (training run)

| Field | Value |
| --- | --- |
| dataset | tweet |
| model | microsoft/deberta-v3-base |
| best_dev_f1 | 0.7471048591933469 |
| timestamp | 2026-09-27T17:54:17.857345 |

**test_metrics**

| Field | Value |
| --- | --- |
| accuracy | 0.7572254335260116 |
| macro_f1 | 0.7471048591933469 |
| loss | 1.0217605009675026 |

</details>

## All domains

| Checkpoint | Accuracy | Macro-F1 |
| --- | --- | --- |
| All domains (gold test) | 82.22% | 70.76% |
| Sarcasm Best (gold test) | 81.90% | 73.53% |
| Sarcasm Last (gold test) | 81.65% | 73.23% |

<details>
<summary>All domains run details and timestamps</summary>

### All domains (gold test)

| Field | Value |
| --- | --- |
| dataset | all_domains |
| model | microsoft/deberta-v3-base |
| best_dev_f1 | 0.722635535795368 |
| timestamp | 2026-12-28T20:53:06.863230 |
| selection_metric | mean validation macro-F1 across the three domains |
| best_epoch | 3 |

**test_metrics**

| Field | Value |
| --- | --- |
| loss | 0.49159692973123803 |
| accuracy | 0.8221774193548387 |
| macro_f1 | 0.7076310974972282 |
| num_targets | 2480 |
| domain_macro_f1 | 0.7101480790653624 |

**test_metrics / report**

| Field | Value |
| --- | --- |
| accuracy | 0.8221774193548387 |

**test_metrics / report / negative**

| Field | Value |
| --- | --- |
| precision | 0.7523105360443623 |
| recall | 0.8189134808853119 |
| f1-score | 0.7842003853564548 |
| support | 497.0 |

**test_metrics / report / neutral**

| Field | Value |
| --- | --- |
| precision | 0.7410071942446043 |
| recall | 0.7243319268635724 |
| f1-score | 0.732574679943101 |
| support | 711.0 |

**test_metrics / report / positive**

| Field | Value |
| --- | --- |
| precision | 0.9029363784665579 |
| recall | 0.8913043478260869 |
| f1-score | 0.8970826580226904 |
| support | 1242.0 |

**test_metrics / report / conflict**

| Field | Value |
| --- | --- |
| precision | 0.5555555555555556 |
| recall | 0.3333333333333333 |
| f1-score | 0.4166666666666667 |
| support | 30.0 |

**test_metrics / report / macro avg**

| Field | Value |
| --- | --- |
| precision | 0.73795241607777 |
| recall | 0.6919707722270761 |
| f1-score | 0.7076310974972282 |
| support | 2480.0 |

**test_metrics / report / weighted avg**

| Field | Value |
| --- | --- |
| precision | 0.8221242339693925 |
| recall | 0.8221774193548387 |
| f1-score | 0.8214858267039855 |
| support | 2480.0 |

**test_metrics / per_domain**

| Item | accuracy | macro_f1 | num_targets |
| --- | --- | --- | --- |
| laptop | 0.8103975535168195 | 0.6801893932417787 | 654 |
| restaurant | 0.8774250440917107 | 0.7282839220004329 | 1134 |
| twitter | 0.7427745664739884 | 0.7219709219538754 | 692 |

**split_sizes**

| Item | sentences | targets |
| --- | --- | --- |
| train | 8799 | 11064 |
| dev | 977 | 1230 |
| test | 1720 | 2480 |

### Sarcasm fine-tuning and validation

| Field | Value |
| --- | --- |
| synthetic_examples | 500 |
| replay_sentences | 1500 |

**source_synthetic_validation**

| Field | Value |
| --- | --- |
| loss | 4.482758750915528 |
| accuracy | 0.06 |
| macro_f1 | 0.05660377358490566 |
| num_targets | 50 |

**source_synthetic_validation / report**

| Field | Value |
| --- | --- |
| accuracy | 0.06 |

**source_synthetic_validation / report / negative**

| Field | Value |
| --- | --- |
| precision | 0.0 |
| recall | 0.0 |
| f1-score | 0.0 |
| support | 40.0 |

**source_synthetic_validation / report / neutral**

| Field | Value |
| --- | --- |
| precision | 0.0 |
| recall | 0.0 |
| f1-score | 0.0 |
| support | 0.0 |

**source_synthetic_validation / report / positive**

| Field | Value |
| --- | --- |
| precision | 0.06976744186046512 |
| recall | 0.3 |
| f1-score | 0.11320754716981132 |
| support | 10.0 |

**source_synthetic_validation / report / conflict**

| Field | Value |
| --- | --- |
| precision | 0.0 |
| recall | 0.0 |
| f1-score | 0.0 |
| support | 0.0 |

**source_synthetic_validation / report / macro avg**

| Field | Value |
| --- | --- |
| precision | 0.01744186046511628 |
| recall | 0.075 |
| f1-score | 0.02830188679245283 |
| support | 50.0 |

**source_synthetic_validation / report / weighted avg**

| Field | Value |
| --- | --- |
| precision | 0.013953488372093023 |
| recall | 0.06 |
| f1-score | 0.022641509433962263 |
| support | 50.0 |

**epochs**

**epochs / 1**

| Field | Value |
| --- | --- |
| epoch | 1 |
| selection_score | 0.8127866643012306 |

**epochs / 1 / synthetic_validation**

| Field | Value |
| --- | --- |
| loss | 0.2008880566060543 |
| accuracy | 0.96 |
| macro_f1 | 0.9417249417249417 |
| num_targets | 50 |

**epochs / 1 / synthetic_validation / report**

| Field | Value |
| --- | --- |
| accuracy | 0.96 |

**epochs / 1 / synthetic_validation / report / negative**

| Field | Value |
| --- | --- |
| precision | 1.0 |
| recall | 0.95 |
| f1-score | 0.9743589743589743 |
| support | 40.0 |

**epochs / 1 / synthetic_validation / report / neutral**

| Field | Value |
| --- | --- |
| precision | 0.0 |
| recall | 0.0 |
| f1-score | 0.0 |
| support | 0.0 |

**epochs / 1 / synthetic_validation / report / positive**

| Field | Value |
| --- | --- |
| precision | 0.8333333333333334 |
| recall | 1.0 |
| f1-score | 0.9090909090909091 |
| support | 10.0 |

**epochs / 1 / synthetic_validation / report / conflict**

| Field | Value |
| --- | --- |
| precision | 0.0 |
| recall | 0.0 |
| f1-score | 0.0 |
| support | 0.0 |

**epochs / 1 / synthetic_validation / report / macro avg**

| Field | Value |
| --- | --- |
| precision | 0.45833333333333337 |
| recall | 0.4875 |
| f1-score | 0.47086247086247085 |
| support | 50.0 |

**epochs / 1 / synthetic_validation / report / weighted avg**

| Field | Value |
| --- | --- |
| precision | 0.9666666666666667 |
| recall | 0.96 |
| f1-score | 0.9613053613053612 |
| support | 50.0 |

**epochs / 1 / original_validation**

| Field | Value |
| --- | --- |
| loss | 0.7667527409951861 |
| accuracy | 0.7796747967479675 |
| macro_f1 | 0.6838483868775195 |
| num_targets | 1230 |

**epochs / 1 / original_validation / report**

| Field | Value |
| --- | --- |
| accuracy | 0.7796747967479675 |

**epochs / 1 / original_validation / report / negative**

| Field | Value |
| --- | --- |
| precision | 0.8027681660899654 |
| recall | 0.718266253869969 |
| f1-score | 0.7581699346405228 |
| support | 323.0 |

**epochs / 1 / original_validation / report / neutral**

| Field | Value |
| --- | --- |
| precision | 0.7228637413394919 |
| recall | 0.7399527186761229 |
| f1-score | 0.7313084112149533 |
| support | 423.0 |

**epochs / 1 / original_validation / report / positive**

| Field | Value |
| --- | --- |
| precision | 0.8245967741935484 |
| recall | 0.8683651804670913 |
| f1-score | 0.8459152016546019 |
| support | 471.0 |

**epochs / 1 / original_validation / report / conflict**

| Field | Value |
| --- | --- |
| precision | 0.4166666666666667 |
| recall | 0.38461538461538464 |
| f1-score | 0.4 |
| support | 13.0 |

**epochs / 1 / original_validation / report / macro avg**

| Field | Value |
| --- | --- |
| precision | 0.691723837072418 |
| recall | 0.6777998844071419 |
| f1-score | 0.6838483868775195 |
| support | 1230.0 |

**epochs / 1 / original_validation / report / weighted avg**

| Field | Value |
| --- | --- |
| precision | 0.7795668516630014 |
| recall | 0.7796747967479675 |
| f1-score | 0.778746672204985 |
| support | 1230.0 |

**epochs / 2**

| Field | Value |
| --- | --- |
| epoch | 2 |
| selection_score | 0.8096296668936782 |

**epochs / 2 / synthetic_validation**

| Field | Value |
| --- | --- |
| loss | 0.19924819950014352 |
| accuracy | 0.96 |
| macro_f1 | 0.9417249417249417 |
| num_targets | 50 |

**epochs / 2 / synthetic_validation / report**

| Field | Value |
| --- | --- |
| accuracy | 0.96 |

**epochs / 2 / synthetic_validation / report / negative**

| Field | Value |
| --- | --- |
| precision | 1.0 |
| recall | 0.95 |
| f1-score | 0.9743589743589743 |
| support | 40.0 |

**epochs / 2 / synthetic_validation / report / neutral**

| Field | Value |
| --- | --- |
| precision | 0.0 |
| recall | 0.0 |
| f1-score | 0.0 |
| support | 0.0 |

**epochs / 2 / synthetic_validation / report / positive**

| Field | Value |
| --- | --- |
| precision | 0.8333333333333334 |
| recall | 1.0 |
| f1-score | 0.9090909090909091 |
| support | 10.0 |

**epochs / 2 / synthetic_validation / report / conflict**

| Field | Value |
| --- | --- |
| precision | 0.0 |
| recall | 0.0 |
| f1-score | 0.0 |
| support | 0.0 |

**epochs / 2 / synthetic_validation / report / macro avg**

| Field | Value |
| --- | --- |
| precision | 0.45833333333333337 |
| recall | 0.4875 |
| f1-score | 0.47086247086247085 |
| support | 50.0 |

**epochs / 2 / synthetic_validation / report / weighted avg**

| Field | Value |
| --- | --- |
| precision | 0.9666666666666667 |
| recall | 0.96 |
| f1-score | 0.9613053613053612 |
| support | 50.0 |

**epochs / 2 / original_validation**

| Field | Value |
| --- | --- |
| loss | 0.8385190985551695 |
| accuracy | 0.7731707317073171 |
| macro_f1 | 0.6775343920624146 |
| num_targets | 1230 |

**epochs / 2 / original_validation / report**

| Field | Value |
| --- | --- |
| accuracy | 0.7731707317073171 |

**epochs / 2 / original_validation / report / negative**

| Field | Value |
| --- | --- |
| precision | 0.7709677419354839 |
| recall | 0.739938080495356 |
| f1-score | 0.7551342812006319 |
| support | 323.0 |

**epochs / 2 / original_validation / report / neutral**

| Field | Value |
| --- | --- |
| precision | 0.7428571428571429 |
| recall | 0.6761229314420804 |
| f1-score | 0.7079207920792079 |
| support | 423.0 |

**epochs / 2 / original_validation / report / positive**

| Field | Value |
| --- | --- |
| precision | 0.8049713193116634 |
| recall | 0.8938428874734607 |
| f1-score | 0.8470824949698189 |
| support | 471.0 |

**epochs / 2 / original_validation / report / conflict**

| Field | Value |
| --- | --- |
| precision | 0.4166666666666667 |
| recall | 0.38461538461538464 |
| f1-score | 0.4 |
| support | 13.0 |

**epochs / 2 / original_validation / report / macro avg**

| Field | Value |
| --- | --- |
| precision | 0.6838657176927392 |
| recall | 0.6736298210065704 |
| f1-score | 0.6775343920624146 |
| support | 1230.0 |

**epochs / 2 / original_validation / report / weighted avg**

| Field | Value |
| --- | --- |
| precision | 0.770576674907474 |
| recall | 0.7731707317073171 |
| f1-score | 0.7703534333399136 |
| support | 1230.0 |

**epochs / 3**

| Field | Value |
| --- | --- |
| epoch | 3 |
| selection_score | 0.8085842374119064 |

**epochs / 3 / synthetic_validation**

| Field | Value |
| --- | --- |
| loss | 0.19610595703125 |
| accuracy | 0.96 |
| macro_f1 | 0.9417249417249417 |
| num_targets | 50 |

**epochs / 3 / synthetic_validation / report**

| Field | Value |
| --- | --- |
| accuracy | 0.96 |

**epochs / 3 / synthetic_validation / report / negative**

| Field | Value |
| --- | --- |
| precision | 1.0 |
| recall | 0.95 |
| f1-score | 0.9743589743589743 |
| support | 40.0 |

**epochs / 3 / synthetic_validation / report / neutral**

| Field | Value |
| --- | --- |
| precision | 0.0 |
| recall | 0.0 |
| f1-score | 0.0 |
| support | 0.0 |

**epochs / 3 / synthetic_validation / report / positive**

| Field | Value |
| --- | --- |
| precision | 0.8333333333333334 |
| recall | 1.0 |
| f1-score | 0.9090909090909091 |
| support | 10.0 |

**epochs / 3 / synthetic_validation / report / conflict**

| Field | Value |
| --- | --- |
| precision | 0.0 |
| recall | 0.0 |
| f1-score | 0.0 |
| support | 0.0 |

**epochs / 3 / synthetic_validation / report / macro avg**

| Field | Value |
| --- | --- |
| precision | 0.45833333333333337 |
| recall | 0.4875 |
| f1-score | 0.47086247086247085 |
| support | 50.0 |

**epochs / 3 / synthetic_validation / report / weighted avg**

| Field | Value |
| --- | --- |
| precision | 0.9666666666666667 |
| recall | 0.96 |
| f1-score | 0.9613053613053612 |
| support | 50.0 |

**epochs / 3 / original_validation**

| Field | Value |
| --- | --- |
| loss | 0.8415141197663497 |
| accuracy | 0.7747967479674797 |
| macro_f1 | 0.6754435330988712 |
| num_targets | 1230 |

**epochs / 3 / original_validation / report**

| Field | Value |
| --- | --- |
| accuracy | 0.7747967479674797 |

**epochs / 3 / original_validation / report / negative**

| Field | Value |
| --- | --- |
| precision | 0.7684887459807074 |
| recall | 0.739938080495356 |
| f1-score | 0.7539432176656151 |
| support | 323.0 |

**epochs / 3 / original_validation / report / neutral**

| Field | Value |
| --- | --- |
| precision | 0.7355163727959698 |
| recall | 0.6903073286052009 |
| f1-score | 0.7121951219512195 |
| support | 423.0 |

**epochs / 3 / original_validation / report / positive**

| Field | Value |
| --- | --- |
| precision | 0.8192534381139489 |
| recall | 0.8853503184713376 |
| f1-score | 0.8510204081632653 |
| support | 471.0 |

**epochs / 3 / original_validation / report / conflict**

| Field | Value |
| --- | --- |
| precision | 0.38461538461538464 |
| recall | 0.38461538461538464 |
| f1-score | 0.38461538461538464 |
| support | 13.0 |

**epochs / 3 / original_validation / report / macro avg**

| Field | Value |
| --- | --- |
| precision | 0.6769684853765027 |
| recall | 0.6750527780468197 |
| f1-score | 0.6754435330988712 |
| support | 1230.0 |

**epochs / 3 / original_validation / report / weighted avg**

| Field | Value |
| --- | --- |
| precision | 0.7725314308911656 |
| recall | 0.7747967479674797 |
| f1-score | 0.772855941574193 |
| support | 1230.0 |

### Sarcasm Best (gold test)

| Field | Value |
| --- | --- |
| loss | 0.6560826815906987 |
| accuracy | 0.8189516129032258 |
| macro_f1 | 0.7353346406910656 |
| num_targets | 2480 |

**report**

| Field | Value |
| --- | --- |
| accuracy | 0.8189516129032258 |

**report / negative**

| Field | Value |
| --- | --- |
| precision | 0.7730769230769231 |
| recall | 0.8088531187122736 |
| f1-score | 0.7905604719764012 |
| support | 497.0 |

**report / neutral**

| Field | Value |
| --- | --- |
| precision | 0.7644230769230769 |
| recall | 0.6708860759493671 |
| f1-score | 0.7146067415730337 |
| support | 711.0 |

**report / positive**

| Field | Value |
| --- | --- |
| precision | 0.8672768878718535 |
| recall | 0.9154589371980676 |
| f1-score | 0.8907168037602821 |
| support | 1242.0 |

**report / conflict**

| Field | Value |
| --- | --- |
| precision | 0.6 |
| recall | 0.5 |
| f1-score | 0.5454545454545454 |
| support | 30.0 |

**report / macro avg**

| Field | Value |
| --- | --- |
| precision | 0.7511942219679634 |
| recall | 0.723799532964927 |
| f1-score | 0.7353346406910656 |
| support | 2480.0 |

**report / weighted avg**

| Field | Value |
| --- | --- |
| precision | 0.8156781988703147 |
| recall | 0.8189516129032258 |
| f1-score | 0.8159789735744375 |
| support | 2480.0 |

### Sarcasm Last (gold test)

| Field | Value |
| --- | --- |
| loss | 0.719805102482731 |
| accuracy | 0.8165322580645161 |
| macro_f1 | 0.7323371758513687 |
| num_targets | 2480 |

**report**

| Field | Value |
| --- | --- |
| accuracy | 0.8165322580645161 |

**report / negative**

| Field | Value |
| --- | --- |
| precision | 0.7531531531531531 |
| recall | 0.8410462776659959 |
| f1-score | 0.7946768060836502 |
| support | 497.0 |

**report / neutral**

| Field | Value |
| --- | --- |
| precision | 0.7835951134380453 |
| recall | 0.6315049226441631 |
| f1-score | 0.6993769470404985 |
| support | 711.0 |

**report / positive**

| Field | Value |
| --- | --- |
| precision | 0.8613413715146948 |
| recall | 0.9202898550724637 |
| f1-score | 0.8898404048267808 |
| support | 1242.0 |

**report / conflict**

| Field | Value |
| --- | --- |
| precision | 0.6 |
| recall | 0.5 |
| f1-score | 0.5454545454545454 |
| support | 30.0 |

**report / macro avg**

| Field | Value |
| --- | --- |
| precision | 0.7495224095264733 |
| recall | 0.7232102638456557 |
| f1-score | 0.7323371758513687 |
| support | 2480.0 |

**report / weighted avg**

| Field | Value |
| --- | --- |
| precision | 0.81420936540033 |
| recall | 0.8165322580645161 |
| f1-score | 0.8119987101322044 |
| support | 2480.0 |

</details>

<details>
<summary>Original records (full precision)</summary>


## `benchmarks_specialists.json`

```json
{
  "laptop_4way": {
    "dataset": "laptop_4way",
    "overall": {
      "accuracy": 0.8012232415902141,
      "macro_f1": 0.5796285192090613,
      "loss": 0.6723407813244395
    },
    "neutral_only": {
      "accuracy": 0.6153846153846154,
      "num_examples": 169
    },
    "single_vs_multi": {
      "single": {
        "accuracy": 0.7894736842105263,
        "macro_f1": 0.557556618279398
      },
      "multi": {
        "accuracy": 0.8092783505154639,
        "macro_f1": 0.5891825845215676
      }
    }
  },
  "restaurant_3way": {
    "dataset": "restaurant_3way",
    "overall": {
      "accuracy": 0.8758928571428571,
      "macro_f1": 0.8018886354681816,
      "loss": 0.4015771751843491
    },
    "neutral_only": {
      "accuracy": 0.5510204081632653,
      "num_examples": 196
    },
    "single_vs_multi": {
      "single": {
        "accuracy": 0.8982456140350877,
        "macro_f1": 0.8399798051793775
      },
      "multi": {
        "accuracy": 0.8682634730538922,
        "macro_f1": 0.7887837217796836
      }
    }
  },
  "restaurant_4way": {
    "dataset": "restaurant_4way",
    "overall": {
      "accuracy": 0.8650793650793651,
      "macro_f1": 0.7359253923639809,
      "loss": 0.41871479050697463
    },
    "neutral_only": {
      "accuracy": 0.5510204081632653,
      "num_examples": 196
    },
    "single_vs_multi": {
      "single": {
        "accuracy": 0.8827586206896552,
        "macro_f1": 0.790423214882337
      },
      "multi": {
        "accuracy": 0.8590047393364929,
        "macro_f1": 0.70255222198111
      }
    }
  },
  "tweet": {
    "dataset": "tweet",
    "overall": {
      "accuracy": 0.7572254335260116,
      "macro_f1": 0.7471048591933469,
      "loss": 1.0217605009675026
    },
    "neutral_only": {
      "accuracy": 0.791907514450867,
      "num_examples": 346
    }
  },
  "laptop_3way": {
    "dataset": "laptop_3way",
    "checkpoint": "outputs/models/laptop_3way/best_model.pt",
    "test_split": "datasets/semeval14/laptops/3way/Laptops_Test_Gold_3way",
    "num_sentences": 411,
    "overall": {
      "accuracy": 0.4153605015673981,
      "macro_f1": 0.30922226542497705,
      "num_examples": 638,
      "loss": 1.0923426639884244
    },
    "neutral_only": {
      "accuracy": 0.03550295857988166,
      "num_examples": 169
    },
    "single_vs_multi": {
      "single": {
        "accuracy": 0.39768339768339767,
        "macro_f1": 0.31024459429321743,
        "num_examples": 259
      },
      "multi": {
        "accuracy": 0.42744063324538256,
        "macro_f1": 0.3069912628110167,
        "num_examples": 379
      }
    }
  }
}

```

## `results_all_domains.json`

```json
{
  "dataset": "all_domains",
  "model": "microsoft/deberta-v3-base",
  "best_dev_f1": 0.722635535795368,
  "test_metrics": {
    "loss": 0.49159692973123803,
    "accuracy": 0.8221774193548387,
    "macro_f1": 0.7076310974972282,
    "num_targets": 2480,
    "report": {
      "negative": {
        "precision": 0.7523105360443623,
        "recall": 0.8189134808853119,
        "f1-score": 0.7842003853564548,
        "support": 497.0
      },
      "neutral": {
        "precision": 0.7410071942446043,
        "recall": 0.7243319268635724,
        "f1-score": 0.732574679943101,
        "support": 711.0
      },
      "positive": {
        "precision": 0.9029363784665579,
        "recall": 0.8913043478260869,
        "f1-score": 0.8970826580226904,
        "support": 1242.0
      },
      "conflict": {
        "precision": 0.5555555555555556,
        "recall": 0.3333333333333333,
        "f1-score": 0.4166666666666667,
        "support": 30.0
      },
      "accuracy": 0.8221774193548387,
      "macro avg": {
        "precision": 0.73795241607777,
        "recall": 0.6919707722270761,
        "f1-score": 0.7076310974972282,
        "support": 2480.0
      },
      "weighted avg": {
        "precision": 0.8221242339693925,
        "recall": 0.8221774193548387,
        "f1-score": 0.8214858267039855,
        "support": 2480.0
      }
    },
    "per_domain": {
      "laptop": {
        "accuracy": 0.8103975535168195,
        "macro_f1": 0.6801893932417787,
        "num_targets": 654
      },
      "restaurant": {
        "accuracy": 0.8774250440917107,
        "macro_f1": 0.7282839220004329,
        "num_targets": 1134
      },
      "twitter": {
        "accuracy": 0.7427745664739884,
        "macro_f1": 0.7219709219538754,
        "num_targets": 692
      }
    },
    "domain_macro_f1": 0.7101480790653624
  },
  "timestamp": "2026-12-28T20:53:06.863230",
  "selection_metric": "mean validation macro-F1 across the three domains",
  "best_epoch": 3,
  "split_sizes": {
    "train": {
      "sentences": 8799,
      "targets": 11064
    },
    "dev": {
      "sentences": 977,
      "targets": 1230
    },
    "test": {
      "sentences": 1720,
      "targets": 2480
    }
  }
}
```

## `results_all_domains_sarcasm.json`

```json
{
  "synthetic_examples": 500,
  "replay_sentences": 1500,
  "source_synthetic_validation": {
    "loss": 4.482758750915528,
    "accuracy": 0.06,
    "macro_f1": 0.05660377358490566,
    "num_targets": 50,
    "report": {
      "negative": {
        "precision": 0.0,
        "recall": 0.0,
        "f1-score": 0.0,
        "support": 40.0
      },
      "neutral": {
        "precision": 0.0,
        "recall": 0.0,
        "f1-score": 0.0,
        "support": 0.0
      },
      "positive": {
        "precision": 0.06976744186046512,
        "recall": 0.3,
        "f1-score": 0.11320754716981132,
        "support": 10.0
      },
      "conflict": {
        "precision": 0.0,
        "recall": 0.0,
        "f1-score": 0.0,
        "support": 0.0
      },
      "accuracy": 0.06,
      "macro avg": {
        "precision": 0.01744186046511628,
        "recall": 0.075,
        "f1-score": 0.02830188679245283,
        "support": 50.0
      },
      "weighted avg": {
        "precision": 0.013953488372093023,
        "recall": 0.06,
        "f1-score": 0.022641509433962263,
        "support": 50.0
      }
    }
  },
  "epochs": [
    {
      "epoch": 1,
      "selection_score": 0.8127866643012306,
      "synthetic_validation": {
        "loss": 0.2008880566060543,
        "accuracy": 0.96,
        "macro_f1": 0.9417249417249417,
        "num_targets": 50,
        "report": {
          "negative": {
            "precision": 1.0,
            "recall": 0.95,
            "f1-score": 0.9743589743589743,
            "support": 40.0
          },
          "neutral": {
            "precision": 0.0,
            "recall": 0.0,
            "f1-score": 0.0,
            "support": 0.0
          },
          "positive": {
            "precision": 0.8333333333333334,
            "recall": 1.0,
            "f1-score": 0.9090909090909091,
            "support": 10.0
          },
          "conflict": {
            "precision": 0.0,
            "recall": 0.0,
            "f1-score": 0.0,
            "support": 0.0
          },
          "accuracy": 0.96,
          "macro avg": {
            "precision": 0.45833333333333337,
            "recall": 0.4875,
            "f1-score": 0.47086247086247085,
            "support": 50.0
          },
          "weighted avg": {
            "precision": 0.9666666666666667,
            "recall": 0.96,
            "f1-score": 0.9613053613053612,
            "support": 50.0
          }
        }
      },
      "original_validation": {
        "loss": 0.7667527409951861,
        "accuracy": 0.7796747967479675,
        "macro_f1": 0.6838483868775195,
        "num_targets": 1230,
        "report": {
          "negative": {
            "precision": 0.8027681660899654,
            "recall": 0.718266253869969,
            "f1-score": 0.7581699346405228,
            "support": 323.0
          },
          "neutral": {
            "precision": 0.7228637413394919,
            "recall": 0.7399527186761229,
            "f1-score": 0.7313084112149533,
            "support": 423.0
          },
          "positive": {
            "precision": 0.8245967741935484,
            "recall": 0.8683651804670913,
            "f1-score": 0.8459152016546019,
            "support": 471.0
          },
          "conflict": {
            "precision": 0.4166666666666667,
            "recall": 0.38461538461538464,
            "f1-score": 0.4,
            "support": 13.0
          },
          "accuracy": 0.7796747967479675,
          "macro avg": {
            "precision": 0.691723837072418,
            "recall": 0.6777998844071419,
            "f1-score": 0.6838483868775195,
            "support": 1230.0
          },
          "weighted avg": {
            "precision": 0.7795668516630014,
            "recall": 0.7796747967479675,
            "f1-score": 0.778746672204985,
            "support": 1230.0
          }
        }
      }
    },
    {
      "epoch": 2,
      "selection_score": 0.8096296668936782,
      "synthetic_validation": {
        "loss": 0.19924819950014352,
        "accuracy": 0.96,
        "macro_f1": 0.9417249417249417,
        "num_targets": 50,
        "report": {
          "negative": {
            "precision": 1.0,
            "recall": 0.95,
            "f1-score": 0.9743589743589743,
            "support": 40.0
          },
          "neutral": {
            "precision": 0.0,
            "recall": 0.0,
            "f1-score": 0.0,
            "support": 0.0
          },
          "positive": {
            "precision": 0.8333333333333334,
            "recall": 1.0,
            "f1-score": 0.9090909090909091,
            "support": 10.0
          },
          "conflict": {
            "precision": 0.0,
            "recall": 0.0,
            "f1-score": 0.0,
            "support": 0.0
          },
          "accuracy": 0.96,
          "macro avg": {
            "precision": 0.45833333333333337,
            "recall": 0.4875,
            "f1-score": 0.47086247086247085,
            "support": 50.0
          },
          "weighted avg": {
            "precision": 0.9666666666666667,
            "recall": 0.96,
            "f1-score": 0.9613053613053612,
            "support": 50.0
          }
        }
      },
      "original_validation": {
        "loss": 0.8385190985551695,
        "accuracy": 0.7731707317073171,
        "macro_f1": 0.6775343920624146,
        "num_targets": 1230,
        "report": {
          "negative": {
            "precision": 0.7709677419354839,
            "recall": 0.739938080495356,
            "f1-score": 0.7551342812006319,
            "support": 323.0
          },
          "neutral": {
            "precision": 0.7428571428571429,
            "recall": 0.6761229314420804,
            "f1-score": 0.7079207920792079,
            "support": 423.0
          },
          "positive": {
            "precision": 0.8049713193116634,
            "recall": 0.8938428874734607,
            "f1-score": 0.8470824949698189,
            "support": 471.0
          },
          "conflict": {
            "precision": 0.4166666666666667,
            "recall": 0.38461538461538464,
            "f1-score": 0.4,
            "support": 13.0
          },
          "accuracy": 0.7731707317073171,
          "macro avg": {
            "precision": 0.6838657176927392,
            "recall": 0.6736298210065704,
            "f1-score": 0.6775343920624146,
            "support": 1230.0
          },
          "weighted avg": {
            "precision": 0.770576674907474,
            "recall": 0.7731707317073171,
            "f1-score": 0.7703534333399136,
            "support": 1230.0
          }
        }
      }
    },
    {
      "epoch": 3,
      "selection_score": 0.8085842374119064,
      "synthetic_validation": {
        "loss": 0.19610595703125,
        "accuracy": 0.96,
        "macro_f1": 0.9417249417249417,
        "num_targets": 50,
        "report": {
          "negative": {
            "precision": 1.0,
            "recall": 0.95,
            "f1-score": 0.9743589743589743,
            "support": 40.0
          },
          "neutral": {
            "precision": 0.0,
            "recall": 0.0,
            "f1-score": 0.0,
            "support": 0.0
          },
          "positive": {
            "precision": 0.8333333333333334,
            "recall": 1.0,
            "f1-score": 0.9090909090909091,
            "support": 10.0
          },
          "conflict": {
            "precision": 0.0,
            "recall": 0.0,
            "f1-score": 0.0,
            "support": 0.0
          },
          "accuracy": 0.96,
          "macro avg": {
            "precision": 0.45833333333333337,
            "recall": 0.4875,
            "f1-score": 0.47086247086247085,
            "support": 50.0
          },
          "weighted avg": {
            "precision": 0.9666666666666667,
            "recall": 0.96,
            "f1-score": 0.9613053613053612,
            "support": 50.0
          }
        }
      },
      "original_validation": {
        "loss": 0.8415141197663497,
        "accuracy": 0.7747967479674797,
        "macro_f1": 0.6754435330988712,
        "num_targets": 1230,
        "report": {
          "negative": {
            "precision": 0.7684887459807074,
            "recall": 0.739938080495356,
            "f1-score": 0.7539432176656151,
            "support": 323.0
          },
          "neutral": {
            "precision": 0.7355163727959698,
            "recall": 0.6903073286052009,
            "f1-score": 0.7121951219512195,
            "support": 423.0
          },
          "positive": {
            "precision": 0.8192534381139489,
            "recall": 0.8853503184713376,
            "f1-score": 0.8510204081632653,
            "support": 471.0
          },
          "conflict": {
            "precision": 0.38461538461538464,
            "recall": 0.38461538461538464,
            "f1-score": 0.38461538461538464,
            "support": 13.0
          },
          "accuracy": 0.7747967479674797,
          "macro avg": {
            "precision": 0.6769684853765027,
            "recall": 0.6750527780468197,
            "f1-score": 0.6754435330988712,
            "support": 1230.0
          },
          "weighted avg": {
            "precision": 0.7725314308911656,
            "recall": 0.7747967479674797,
            "f1-score": 0.772855941574193,
            "support": 1230.0
          }
        }
      }
    }
  ],
  "checkpoints": {
    "last": {
      "loss": 0.719805102482731,
      "accuracy": 0.8165322580645161,
      "macro_f1": 0.7323371758513687,
      "num_targets": 2480,
      "report": {
        "negative": {
          "precision": 0.7531531531531531,
          "recall": 0.8410462776659959,
          "f1-score": 0.7946768060836502,
          "support": 497.0
        },
        "neutral": {
          "precision": 0.7835951134380453,
          "recall": 0.6315049226441631,
          "f1-score": 0.6993769470404985,
          "support": 711.0
        },
        "positive": {
          "precision": 0.8613413715146948,
          "recall": 0.9202898550724637,
          "f1-score": 0.8898404048267808,
          "support": 1242.0
        },
        "conflict": {
          "precision": 0.6,
          "recall": 0.5,
          "f1-score": 0.5454545454545454,
          "support": 30.0
        },
        "accuracy": 0.8165322580645161,
        "macro avg": {
          "precision": 0.7495224095264733,
          "recall": 0.7232102638456557,
          "f1-score": 0.7323371758513687,
          "support": 2480.0
        },
        "weighted avg": {
          "precision": 0.81420936540033,
          "recall": 0.8165322580645161,
          "f1-score": 0.8119987101322044,
          "support": 2480.0
        }
      }
    },
    "best": {
      "loss": 0.6560826815906987,
      "accuracy": 0.8189516129032258,
      "macro_f1": 0.7353346406910656,
      "num_targets": 2480,
      "report": {
        "negative": {
          "precision": 0.7730769230769231,
          "recall": 0.8088531187122736,
          "f1-score": 0.7905604719764012,
          "support": 497.0
        },
        "neutral": {
          "precision": 0.7644230769230769,
          "recall": 0.6708860759493671,
          "f1-score": 0.7146067415730337,
          "support": 711.0
        },
        "positive": {
          "precision": 0.8672768878718535,
          "recall": 0.9154589371980676,
          "f1-score": 0.8907168037602821,
          "support": 1242.0
        },
        "conflict": {
          "precision": 0.6,
          "recall": 0.5,
          "f1-score": 0.5454545454545454,
          "support": 30.0
        },
        "accuracy": 0.8189516129032258,
        "macro avg": {
          "precision": 0.7511942219679634,
          "recall": 0.723799532964927,
          "f1-score": 0.7353346406910656,
          "support": 2480.0
        },
        "weighted avg": {
          "precision": 0.8156781988703147,
          "recall": 0.8189516129032258,
          "f1-score": 0.8159789735744375,
          "support": 2480.0
        }
      }
    }
  }
}

```

## `results_laptop_3way.json`

```json
{
  "dataset": "laptop_3way",
  "model": "microsoft/deberta-v3-base",
  "best_dev_f1": 0.32679738562091504,
  "test_metrics": {
    "accuracy": 0.5185185185185185,
    "macro_f1": 0.32679738562091504,
    "loss": 1.0140433311462402
  },
  "timestamp": "2026-09-14T11:54:17.844308"
}
```

## `results_laptop_4way.json`

```json
{
  "dataset": "laptop_4way",
  "model": "microsoft/deberta-v3-base",
  "best_dev_f1": 0.5796285192090613,
  "test_metrics": {
    "accuracy": 0.8012232415902141,
    "macro_f1": 0.5796285192090613,
    "loss": 0.6723407813244395
  },
  "timestamp": "2026-09-27T16:29:50.333177"
}
```

## `results_restaurant_3way.json`

```json
{
  "dataset": "restaurant_3way",
  "model": "microsoft/deberta-v3-base",
  "best_dev_f1": 0.8018886354681816,
  "test_metrics": {
    "accuracy": 0.8758928571428571,
    "macro_f1": 0.8018886354681816,
    "loss": 0.4015771751843491
  },
  "timestamp": "2026-09-27T16:48:23.873605"
}
```

## `results_restaurant_4way.json`

```json
{
  "dataset": "restaurant_4way",
  "model": "microsoft/deberta-v3-base",
  "best_dev_f1": 0.7359253923639809,
  "test_metrics": {
    "accuracy": 0.8650793650793651,
    "macro_f1": 0.7359253923639809,
    "loss": 0.41871479050697463
  },
  "timestamp": "2026-09-27T17:02:34.465795"
}
```

## `results_tweet.json`

```json
{
  "dataset": "tweet",
  "model": "microsoft/deberta-v3-base",
  "best_dev_f1": 0.7471048591933469,
  "test_metrics": {
    "accuracy": 0.7572254335260116,
    "macro_f1": 0.7471048591933469,
    "loss": 1.0217605009675026
  },
  "timestamp": "2026-09-27T17:54:17.857345"
}
```

</details>
