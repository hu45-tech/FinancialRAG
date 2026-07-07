# Hybrid RAG vs Full FinancialRAG Validation

## Summary

| System | Samples | Completed | Failed | Evidence Hit | Answer Correctness | Citation Support | Insufficient Handling | Follow-up Resolution | Context Safety |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| full_financialrag | 21 | 21 | 0 | 0.5238 | 0.6825 | 0.5238 | 0.2944 | 0.7792 | 1.0000 |
| hybrid_rag | 21 | 21 | 0 | 0.2143 | 0.5397 | 0.2143 | 0.0000 | 0.7792 | 0.7143 |

## Per-Sample Scores

| System | Sample | Type | Evidence | Answer | Citation | Insufficient | Follow-up | Context |
|---|---|---|---:|---:|---:|---:|---:|---:|
| hybrid_rag | HLLY_01 | metric_lookup | 0.0000 | 0.3333 | 0.0000 | - | - | 1.0000 |
| hybrid_rag | HLLY_02 | metric_comparison | 0.0000 | 0.5000 | 0.0000 | - | - | 1.0000 |
| hybrid_rag | HLLY_03 | explanation | 1.0000 | 0.6667 | 1.0000 | - | - | 1.0000 |
| hybrid_rag | HLLY_04 | disclosure_lookup | 0.0000 | 1.0000 | 0.0000 | - | - | 1.0000 |
| hybrid_rag | HLLY_05 | insufficient_evidence | 0.0000 | 0.0000 | 0.0000 | 0.0000 | - | 1.0000 |
| hybrid_rag | HLLY_06 | follow_up | 0.0000 | 0.0000 | 0.0000 | - | 0.5250 | 0.0000 |
| hybrid_rag | CFT_01 | metric_lookup | 0.0000 | 1.0000 | 0.0000 | - | - | 1.0000 |
| hybrid_rag | CFT_02 | metric_comparison | 0.0000 | 0.0000 | 0.0000 | - | - | 1.0000 |
| hybrid_rag | CFT_03 | explanation | 0.0000 | 0.3333 | 0.0000 | - | - | 1.0000 |
| hybrid_rag | CFT_04 | disclosure_lookup | 1.0000 | 1.0000 | 1.0000 | - | - | 1.0000 |
| hybrid_rag | CFT_05 | insufficient_evidence | 0.0000 | 0.0000 | 0.0000 | 0.0000 | - | 1.0000 |
| hybrid_rag | CFT_06 | follow_up | 1.0000 | 0.3333 | 1.0000 | - | 0.6250 | 0.0000 |
| hybrid_rag | MERCIA_01 | metric_lookup | 0.5000 | 0.5000 | 0.5000 | - | - | 1.0000 |
| hybrid_rag | MERCIA_02 | metric_comparison | 0.0000 | 1.0000 | 0.0000 | - | - | 1.0000 |
| hybrid_rag | MERCIA_03 | explanation | 0.0000 | 0.6667 | 0.0000 | - | - | 1.0000 |
| hybrid_rag | MERCIA_04 | disclosure_lookup | 0.0000 | 1.0000 | 0.0000 | - | - | 1.0000 |
| hybrid_rag | MERCIA_05 | insufficient_evidence | 0.5000 | 0.0000 | 0.5000 | 0.0000 | - | 1.0000 |
| hybrid_rag | MERCIA_06 | follow_up | 0.5000 | 1.0000 | 0.5000 | - | 0.8250 | 0.0000 |
| hybrid_rag | HLLY_07 | follow_up | 0.0000 | 0.5000 | 0.0000 | - | 0.8500 | 0.0000 |
| hybrid_rag | CFT_07 | follow_up | 0.0000 | 0.5000 | 0.0000 | - | 0.8500 | 0.0000 |
| hybrid_rag | MERCIA_07 | follow_up | 0.0000 | 1.0000 | 0.0000 | - | 1.0000 | 0.0000 |
| full_financialrag | HLLY_01 | metric_lookup | 0.5000 | 1.0000 | 0.5000 | - | - | 1.0000 |
| full_financialrag | HLLY_02 | metric_comparison | 0.0000 | 1.0000 | 0.0000 | - | - | 1.0000 |
| full_financialrag | HLLY_03 | explanation | 1.0000 | 0.3333 | 1.0000 | - | - | 1.0000 |
| full_financialrag | HLLY_04 | disclosure_lookup | 0.0000 | 1.0000 | 0.0000 | - | - | 1.0000 |
| full_financialrag | HLLY_05 | insufficient_evidence | 0.0000 | 0.6667 | 0.0000 | 0.8833 | - | 1.0000 |
| full_financialrag | HLLY_06 | follow_up | 0.5000 | 0.0000 | 0.5000 | - | 0.5250 | 1.0000 |
| full_financialrag | CFT_01 | metric_lookup | 1.0000 | 1.0000 | 1.0000 | - | - | 1.0000 |
| full_financialrag | CFT_02 | metric_comparison | 1.0000 | 1.0000 | 1.0000 | - | - | 1.0000 |
| full_financialrag | CFT_03 | explanation | 1.0000 | 1.0000 | 1.0000 | - | - | 1.0000 |
| full_financialrag | CFT_04 | disclosure_lookup | 1.0000 | 1.0000 | 1.0000 | - | - | 1.0000 |
| full_financialrag | CFT_05 | insufficient_evidence | 0.0000 | 0.0000 | 0.0000 | 0.0000 | - | 1.0000 |
| full_financialrag | CFT_06 | follow_up | 1.0000 | 0.3333 | 1.0000 | - | 0.6250 | 1.0000 |
| full_financialrag | MERCIA_01 | metric_lookup | 1.0000 | 0.5000 | 1.0000 | - | - | 1.0000 |
| full_financialrag | MERCIA_02 | metric_comparison | 0.0000 | 0.5000 | 0.0000 | - | - | 1.0000 |
| full_financialrag | MERCIA_03 | explanation | 1.0000 | 1.0000 | 1.0000 | - | - | 1.0000 |
| full_financialrag | MERCIA_04 | disclosure_lookup | 0.5000 | 1.0000 | 0.5000 | - | - | 1.0000 |
| full_financialrag | MERCIA_05 | insufficient_evidence | 0.5000 | 0.0000 | 0.5000 | 0.0000 | - | 1.0000 |
| full_financialrag | MERCIA_06 | follow_up | 0.0000 | 1.0000 | 0.0000 | - | 0.8250 | 1.0000 |
| full_financialrag | HLLY_07 | follow_up | 0.0000 | 0.5000 | 0.0000 | - | 0.8500 | 1.0000 |
| full_financialrag | CFT_07 | follow_up | 1.0000 | 1.0000 | 1.0000 | - | 1.0000 | 1.0000 |
| full_financialrag | MERCIA_07 | follow_up | 0.0000 | 0.5000 | 0.0000 | - | 0.8500 | 1.0000 |
