# Lab Interativo — Demo 7: Atenção (Q, K, V), Transformers & Spam por SMS

Aplicação web interativa (Streamlit) criada como material complementar de estudo para a **Aula 3 — Artificial Intelligence & Robotics Trends** (MBA em Cyber Security — FIAP).

## Créditos e Referências
- **Material original:** Prof. Dr. Ahirton Lopes — [ahirtonlopes/AI-and-Robotics-Trends](https://github.com/ahirtonlopes/AI-and-Robotics-Trends)
- **Notebook base:** [Notebooks/Demo7_Atencao_Transformers.ipynb](https://github.com/ahirtonlopes/AI-and-Robotics-Trends/blob/main/Notebooks/Demo7_Atencao_Transformers.ipynb)
- **Base de dados:** SMS Spam Collection — Almeida, T.A., Gómez Hidalgo, J.M., & Yamakami, A. (ACM DocEng, 2011), baixada diretamente da UCI em tempo de execução (não redistribuída neste repositório).
- **Artigo base:** Vaswani et al. (2017) — *"Attention Is All You Need"*.

## O que você pode explorar no laboratório
- **Tour Guiado em 8 passos (`🧭 Tour Guiado`):** percorre toda a jornada de RNNs e Q/K/V até o Mini Transformer treinado, ablação, envenenamento e NER/Q&A em segurança.
- **Inferência, Mapas de Atenção & Ablação AO VIVO (Exercício 1):** digite ou edite qualquer SMS (testando evasões como `fr3e`, espaços e sinônimos) e compare na hora **Naive Bayes**, **Regressão Logística** e o **Mini Transformer treinado** (rodando em NumPy puro), vendo o mapa de atenção real (4 cabeças) e o teste de ablação `[UNK]` lado a lado.
- **5 Sementes & Limiar de Custo FP/FN (Exercício 2):** veja por que uma execução isolada engana e ajuste o limiar entre cenários de banco vs app pessoal.
- **Envenenamento de Dados (Exercício 3):** compare o impacto de inverter `5%`, `10%` e `20%` dos rótulos de spam no treino.
- **Mecânica do Transformer:** simulador de `Attention(Q, K, V)`, *Positional Encoding* (senos/cossenos) e custo quadrático `O(n²)`.
- **NER × Regex & Q&A em Segurança:** veja exatamente o que o NER genérico encontra e o que deixa passar (`Emotet`, IP, CVE).
- **Guia de Estudo & Quiz (`📘`):** 3 abas completas + 6 perguntas de múltipla escolha.

## Rodar localmente
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Licença
Distribuído sob licença [MIT](LICENSE).
