```mermaid
flowchart TD
    A["vision layer 输入 hidden_states"] --> B["Linear 得到 Q"]
    A --> C["Linear 得到 K"]
    A --> D["Linear 得到 V"]

    E["根据 grid_sizes / merge_sizes<br/>生成图片二维位置"]
    E --> F["生成 rope_cos / rope_sin"]

    F --> G["对 Q 加 RoPE"]
    B --> G

    F --> H["对 K 加 RoPE"]
    C --> H

    G --> I["Q_rope"]
    H --> J["K_rope"]
    D --> K["V"]

    I --> L["attention score = Q_rope @ K_rope^T"]
    J --> L
    L --> M["softmax"]
    M --> N["attention output = weight @ V"]
    K --> N
```
