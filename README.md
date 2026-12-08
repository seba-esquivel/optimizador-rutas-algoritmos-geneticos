\# Optimizador de Rutas con Algoritmos Genéticos



Motor de optimización combinatoria implementado desde cero en Python y NumPy mediante \*\*Algoritmos Genéticos\*\* para resolver ruteo de distribución de última milla (\*Traveling Salesman Problem\*).



!\[Genetic Optimization](assets/ga\_optimization.png)



\## Operadores Evolutivos Implementados

\- \*\*Selección por Torneo ($k=4$):\*\* Balancea presión selectiva y diversidad genética.

\- \*\*Order Crossover (`OX1`):\*\* Operador de cruce especializado en permutaciones que garantiza rutas válidas sin nodos duplicados.

\- \*\*Mutación por Inversión (`2-opt local`):\*\* Invierte sub-segmentos de ruta para eliminar cruces geométricos y escapar de óptimos locales.

\- \*\*Elitismo:\*\* Preserva el top 10% de individuos entre generaciones garantizando convergencia monótona.



\## Ejecución

```bash

pip install -r requirements.txt

python src/genetic\_optimizer.py

```



