#draw_mermaid_util.py流程图
``` mermaid
---
config:
  flowchart:
    curve: linear
---
graph TD;
	__start__([<p>__start__</p>]):::first
	analyzer(analyzer)
	weather_worker(weather_worker)
	location_worker(location_worker)
	__end__([<p>__end__</p>]):::last
	__start__ --> analyzer;
	analyzer -.  go_location  .-> location_worker;
	analyzer -.  go_weather  .-> weather_worker;
	location_worker --> __end__;
	weather_worker --> __end__;
	classDef default fill:#f2f0ff,line-height:1.2
	classDef first fill-opacity:0
	classDef last fill:#bfb6fc
