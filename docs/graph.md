# Financial Q&A agent

```mermaid
---
config:
  flowchart:
    curve: linear
---
graph TD;
	__start__([<p>__start__</p>]):::first
	understand(understand)
	retrieve(retrieve)
	rerank(rerank)
	grade(grade)
	answer(answer)
	not_found(not_found)
	__end__([<p>__end__</p>]):::last
	__start__ --> understand;
	grade -.-> answer;
	grade -.-> not_found;
	grade -.-> retrieve;
	rerank --> grade;
	retrieve --> rerank;
	understand --> retrieve;
	answer --> __end__;
	not_found --> __end__;
	classDef default fill:#f2f0ff,line-height:1.2
	classDef first fill-opacity:0
	classDef last fill:#bfb6fc

```
