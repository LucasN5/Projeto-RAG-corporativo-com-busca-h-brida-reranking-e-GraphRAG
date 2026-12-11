---
doc_id: "pol-ti-03-v1-0"
tipo: "politica"
titulo: "POL-TI-03 — Política de Backup e Recuperação de Desastres (versão 1.0)"
entidades: ["C13", "P10", "POL-TI-03"]
data: 2025-06-01
---

# POL-TI-03 — Política de Backup e Recuperação de Desastres

| Campo | Informação |
|---|---|
| **Código** | POL-TI-03 |
| **Título** | Política de Backup e Recuperação de Desastres |
| **Versão** | 1.0 |
| **Data de vigência** | 01/06/2025 (1 de junho de 2025) |
| **Área** | Tecnologia da Informação |
| **Responsável** | Patrícia Nogueira, Gerente de Infraestrutura |
| **Gestor imediato** | André Kobayashi |

---

## 1. Objetivo

Estabelecer as diretrizes para a realização de cópias de segurança (backup) e para a recuperação dos sistemas críticos da Nexora Logística S.A. em situações de falha, indisponibilidade ou desastre, de forma a preservar a integridade e a disponibilidade das informações que sustentam as operações de transporte rodoviário de cargas e de armazenagem.

## 2. Abrangência

Esta política se aplica a todos os sistemas críticos da Nexora Logística S.A., bem como às equipes de Tecnologia da Informação responsáveis por sua operação, monitoramento e recuperação, e aos prestadores de serviço envolvidos na execução dos backups.

## 3. Responsabilidades

3.1. A **Gerência de Infraestrutura**, sob responsabilidade de Patrícia Nogueira, é responsável pela manutenção desta política, pelo acompanhamento da execução dos backups e pela coordenação dos testes de restauração.

3.2. A **Gerência de Tecnologia da Informação**, sob a qual se vincula a Gerência de Infraestrutura, é responsável pela supervisão geral do cumprimento desta política, sob responsabilidade de André Kobayashi.

3.3. O **fornecedor contratado no contrato C13** é responsável pela execução dos backups diários dos sistemas críticos, nos termos previstos naquele instrumento.

## 4. Regras

4.1. Deve ser realizado **backup diário de todos os sistemas críticos**, executado pelo serviço contratado no **C13**.

4.2. Os backups devem ser **retidos por 35 dias**.

4.3. Para os sistemas críticos, deve ser observado um **RPO (Recovery Point Objective) de 24 horas** e um **RTO (Recovery Time Objective) de 8 horas**.

4.4. Deve ser realizado **teste de restauração semestral**, a fim de verificar a efetividade dos backups e dos procedimentos de recuperação.

## 5. Disposições Gerais

5.1. Os casos omissos nesta política serão tratados pela Gerência de Infraestrutura, com ciência da Gerência de Tecnologia da Informação.

5.2. Esta política entra em vigor em **1 de junho de 2025** e substitui quaisquer orientações anteriores sobre backup e recuperação de desastres que lhe sejam conflitantes.

5.3. O descumprimento das disposições desta política sujeita o responsável às medidas cabíveis, conforme as normas internas da Nexora Logística S.A.

---

*Documento elaborado pela área de Tecnologia da Informação da Nexora Logística S.A., Campinas/SP.*
