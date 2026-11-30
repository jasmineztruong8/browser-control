**GPU:** NVIDIA L4 (22 GB)  
**Model:** Qwen/Qwen2.5-3B-Instruct, 4-bit, bfloat16, LoRA r=16  
**Start for B, C, D:** SFT adapter trained on the original five-product catalog (`mock_shop_v1.json`); RL on `mock_shop_v2.json` with a 5,000-interaction budget each

| Condition | Val start | Best val | Final val | Test (47) | Train time | Peak GPU |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Base model | | | 3% | 1/47 | | |
| A. SFT (v1 demos) | | 100% on v1 | 27% on v2 | 19/47 | 8.6 min | 6.4 GB |
| B. RLOO, binary | 27% | 70% | 64% | 27/47 | 1.72 h | 12.5 GB |
| C. GRPO, binary | 27% | 70% | 70% | 25/47 | 1.72 h | 12.3 GB |
| D. GRPO, subgoal | 27% | 70% | 67% | 29/47 | 1.69 h | 12.3 GB |

| Test family | A | B | C | D |
| --- | ---: | ---: | ---: | ---: |
| add_to_cart (18) | 9 | 7 | 6 | 9 |
| update_quantity (18) | 8 | 14 | 15 | 14 |
| remove_item (9) | 2 | 6 | 4 | 6 |
| swap_item (2) | 0 | 0 | 0 | 0 |
