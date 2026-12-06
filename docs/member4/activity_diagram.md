# BugWise Activity Diagram

```mermaid
flowchart TD
  A[Submit bug report] --> B[Validate request]
  B --> C[Retrieve resolved similar bugs]
  C --> D[Build developer pair features]
  D --> E[Predict ML relevance]
  E --> F[Score expertise, similarity, recency, workload]
  F --> G{Evidence sufficient?}
  G -- No --> H[Mark manual review]
  G -- Yes --> I[Return ranked Top-K]
  H --> J[Store report and recommendations]
  I --> J
  J --> K[Show explanations in UI]
```
