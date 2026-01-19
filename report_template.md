# Report Template: AI-based PCI & TAC Planning

## Title
AI-based PCI and TAC Planning for 5G Networks

## Abstract
(Write 2-3 sentences summarizing the objective, method, and results.)

## Introduction
(Problem statement, why PCI/TAC assignment matters.)

## Methodology
- Simulation setup: N cells, area, radius
- Adjacency graph: overlap -> edge
- Chromosome: [PCI_0..PCI_N-1 | TAC_0..TAC_N-1]
- Cost: ALPHA * PCI_collisions + BETA * TAC_overlaps + GAMMA * TAC_variance
- GA operators: tournament selection, two-point crossover, mutation

## Results
(Include `pci_assignment.png`, `tac_assignment.png`, `ga_progress.png`, `best_assignment.csv`.)

## Discussion
(Discuss parameter effects, limitations, and improvements.)

## Conclusion
(Summarize findings.)
