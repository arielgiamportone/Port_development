<img src="assets/banner.webp" width="100%" alt="Fishing port development — a teaching model for siting and building an artisanal fishing pier in Ushuaia, with data analysis and a Streamlit app"/>

<p align="center">
  <img src="https://img.shields.io/badge/Teaching_project-2024-22d3ee?style=for-the-badge&labelColor=0b1120" alt="Teaching project, 2024"/>
  <a href="https://doi.org/10.13140/RG.2.2.21488.06403"><img src="https://img.shields.io/badge/Related_preprint-10.13140%2FRG.2.2.21488.06403-22d3ee?style=for-the-badge&labelColor=0b1120" alt="Related preprint DOI"/></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-22d3ee?style=for-the-badge&labelColor=0b1120" alt="MIT license"/></a>
  <img src="https://img.shields.io/badge/App-Streamlit-22d3ee?style=for-the-badge&logo=streamlit&logoColor=white&labelColor=0b1120" alt="Streamlit app"/>
</p>

<p align="center"><a href="#english"><b>English</b></a> · <a href="#español"><b>Español</b></a></p>

---

## English

A **teaching model for fisheries engineering students**: how to site and build a pier for artisanal fishing in Ushuaia (Tierra del Fuego, Argentina). The notebook walks through the functional, physical and technological design of a fishing port (legal and commercial aspects, demand and capacity, berths, depth, maintenance areas, environment and traffic systems) and shows how data analysis supports each decision. A Streamlit app lets students explore a simulated port dataset for Ushuaia and Almanza.

### At a glance

| | |
|---|---|
| **Case** | Pier for the artisanal fleet in Ushuaia, Tierra del Fuego |
| **Design areas** | Functional (legal, commercial, operational, demand, capacity) · physical (berths, depth, access, equipment, environment) · technological (traffic, customs and inspection systems) |
| **Key criterion** | Minimum pier depth of 2 m for the reference vessels |
| **Notebook** | [`Puerto_pesquero.ipynb`](Puerto_pesquero.ipynb): siting analysis, sustainability indicators and port traffic |
| **App** | [`app.py`](app.py): predictive catch analysis, sustainability and design indicators, filters by weather |

### What the analysis shows

The figure redraws the three analyses of the notebook. Comparing vessel draft with pier depth shows at once which boats the 2 m design depth can serve; the radar weighs the economic, environmental and social side of the project; the traffic chart sizes the berths for the monthly arrivals and departures.

<img src="assets/teaching-figures.webp" width="100%" alt="Three charts: vessel draft compared with a 2 m pier depth, a radar of economic, environmental and social indicators, and monthly vessel arrivals and departures"/>

> **Illustrative data.** The notebook and the app use simulated data (the app generates it with `faker`) to teach the method; they are not field measurements. The engineering study of the real case is the preprint below.

### Run the app

```bash
pip install -r requirements.txt
streamlit run app.py
```

### Read more

- Preprint: **Puertos pesqueros: aspectos técnicos para el emplazamiento y construcción de un muelle para la pesca artesanal en Ushuaia** (2024) · DOI [10.13140/RG.2.2.21488.06403](https://doi.org/10.13140/RG.2.2.21488.06403)
- Teaching: the author taught *Puertos Pesqueros* (Fishing Ports) at UTN Tierra del Fuego · [portfolio](https://arielgiamportone.github.io/en/)

---

## Español

Un **proyecto modelo para estudiantes de Ingeniería Pesquera**: cómo emplazar y construir un muelle para la pesca artesanal en Ushuaia (Tierra del Fuego, Argentina). El notebook recorre el diseño funcional, físico y tecnológico de un puerto pesquero (aspectos legales y comerciales, demanda y capacidad, muelles, profundidad, zonas de mantenimiento, medio ambiente y sistemas de tráfico) y muestra cómo el análisis de datos apoya cada decisión. Una app de Streamlit permite explorar un conjunto de datos simulados de los puertos de Ushuaia y Almanza.

### En síntesis

| | |
|---|---|
| **Caso** | Muelle para la flota artesanal de Ushuaia, Tierra del Fuego |
| **Áreas de diseño** | Funcional (legal, comercial, operativa, demanda, capacidad) · física (muelles, profundidad, accesos, equipamiento, medio ambiente) · tecnológica (tráfico, aduanas e inspecciones) |
| **Criterio clave** | Profundidad mínima del muelle de 2 m para las embarcaciones de referencia |
| **Notebook** | [`Puerto_pesquero.ipynb`](Puerto_pesquero.ipynb): análisis del emplazamiento, indicadores de sostenibilidad y tráfico portuario |
| **App** | [`app.py`](app.py): análisis predictivo de capturas, indicadores de sostenibilidad y de diseño, filtros por condiciones climáticas |

### Qué muestra el análisis

La figura de la sección en inglés redibuja los tres análisis del notebook. Comparar el calado de las embarcaciones con la profundidad del muelle muestra de un vistazo qué barcos puede atender una profundidad de diseño de 2 m; el radar pondera el lado económico, ambiental y social del proyecto, y el gráfico de tráfico dimensiona los amarres según las entradas y salidas mensuales.

> **Datos ilustrativos.** El notebook y la app usan datos simulados (la app los genera con `faker`) para enseñar el método; no son mediciones de campo. El estudio de ingeniería del caso real es el preprint de abajo.

### Ejecutar la app

```bash
pip install -r requirements.txt
streamlit run app.py
```

### Más información

- Preprint: **Puertos pesqueros: aspectos técnicos para el emplazamiento y construcción de un muelle para la pesca artesanal en Ushuaia** (2024) · DOI [10.13140/RG.2.2.21488.06403](https://doi.org/10.13140/RG.2.2.21488.06403)
- Docencia: el autor dictó *Puertos Pesqueros* en la UTN Tierra del Fuego · [portfolio](https://arielgiamportone.github.io/)

---

<p align="center"><sub>Ariel Luján Giamportone · <a href="https://arielgiamportone.github.io">arielgiamportone.github.io</a> · <a href="https://orcid.org/0009-0000-1607-9743">ORCID</a></sub></p>
