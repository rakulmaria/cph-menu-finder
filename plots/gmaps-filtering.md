```mermaid
---
config:
  flowchart:
    wrappingWidth: 2000
---
flowchart TB
    raw("Raw Google Maps data<br><i>n = 4,392</i>") -- keep operational places --> op("Operational places<br><i>n = 4,200</i>")
    op -- keep restaurant types --> restaurants("Restaurants<br><i>n = 3,125</i>")

     raw:::plain
     op:::plain
     restaurants:::plain
    classDef plain fill:#fff,stroke:#000,color:#000
    style raw stroke-width:1px,stroke-dasharray: 0
    style op stroke-width:1px,stroke-dasharray: 0
    style restaurants stroke-width:1px,stroke-dasharray: 0
```
