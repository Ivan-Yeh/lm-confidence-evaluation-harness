# LM Confidence Evaluation Harness

- Project map (people and agents): [`AGENTS.md`](AGENTS.md)
- What every result, file and column means: [`docs/results-guide.md`](docs/results-guide.md)
- All results, packed, with unpack instructions: [`data_archive/README.md`](data_archive/README.md)

## Evaluation Framework Logic

```mermaid
stateDiagram
    Config --> DatasetManager
    DatasetManager --> PromptFormatter: Object
    PromptFormatter --> ModelManager: PromptCollection
    ModelManager --> PostProcessing: List(ModelOutputs)
    PostProcessing --> ConfidenceExtraction: List(ModelOutputs)
    ConfidenceExtraction --> Grading: OrganisedOutputs
    Grading --> Metrics: OrganisedOutputs
    Metrics --> ResultsCSV
```