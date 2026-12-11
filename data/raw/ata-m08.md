---
doc_id: "ata-m08"
tipo: "ata"
titulo: "Ata de reunião M08 — Plano de continuidade de TI"
entidades: ["C03", "C13", "F03", "M08", "P09", "P10", "P11", "P12", "P16", "POL-TI-03"]
data: 2025-05-15
---

# Ata de Reunião M08: Plano de Continuidade de TI

**Nexora Logística S.A.**
**Área responsável:** Tecnologia da Informação

| Campo | Informação |
|---|---|
| **Número da ata** | M08 |
| **Data** | 15/05/2025 (15 de maio de 2025) |
| **Assunto** | Plano de continuidade de TI |

**Participantes:**

- André Kobayashi, Diretor de Tecnologia da Informação
- Patrícia Nogueira, Gerente de Infraestrutura
- Rafael Duarte, Coordenador de Segurança da Informação
- Camila Barros, Analista de Sistemas
- Aline Santos, Analista de Compras

---

## 1. Pauta

1. Revisão do contrato C03, hospedagem em nuvem dos sistemas corporativos.
2. Contratação de backup gerenciado e recuperação de desastres (contrato C13).
3. Política de Backup e Recuperação de Desastres (POL-TI-03).
4. Definição do primeiro ambiente a ser testado.
5. Decisões e encaminhamentos.

---

## 2. Discussão por item

### 2.1 Contrato C03: hospedagem em nuvem

André Kobayashi abriu o item apresentando o contrato C03, firmado com a NuvemCerta Tecnologia Ltda. para a hospedagem em nuvem dos sistemas corporativos (ERP, WMS e portal de clientes). O contrato tem valor de R$ 1.320.000,00, vigência de 01/04/2024 (1 de abril de 2024) a 31/03/2027 (31 de março de 2027), totalizando 36 meses. A aprovação é de responsabilidade de Carlos Eduardo Lima, Diretor Financeiro (CFO), e a área gestora é a Tecnologia da Informação.

Patrícia Nogueira ressaltou que os três sistemas hospedados são considerados críticos para a operação de armazenagem e transporte, o que reforça a necessidade de mecanismos robustos de backup e recuperação. Rafael Duarte acrescentou que o plano de continuidade deve tomar o C03 como referência para os testes de restauração.

### 2.2 Contrato C13: backup gerenciado e DR

Em seguida, a equipe tratou do contrato C13, relativo ao serviço de backup gerenciado e recuperação de desastres (DR), também prestado pela NuvemCerta Tecnologia Ltda. O valor é de R$ 150.000,00, com vigência de 01/06/2025 (1 de junho de 2025) a 31/05/2027 (31 de maio de 2027), totalizando 24 meses. Patrícia Nogueira é a aprovadora do contrato, na condição de Gerente de Infraestrutura, e a área gestora é a Tecnologia da Informação.

Aline Santos apresentou a análise do processo de compras, confirmando que a contratação atende aos requisitos formais. Camila Barros questionou a integração entre o serviço do C13 e a rotina de operação dos sistemas, e Patrícia Nogueira esclareceu que o backup diário dos sistemas críticos será executado pelo serviço contratado no C13.

### 2.3 Política POL-TI-03

Patrícia Nogueira apresentou a POL-TI-03, Política de Backup e Recuperação de Desastres, versão 1.0, de responsabilidade da Gerência de Infraestrutura. A política passa a vigorar em 01/06/2025 (1 de junho de 2025) e estabelece as seguintes regras:

- Backup diário de todos os sistemas críticos, executado pelo serviço contratado no C13.
- Retenção de backups por 35 dias.
- RPO de 24 horas e RTO de 8 horas para sistemas críticos.
- Teste de restauração semestral.

Rafael Duarte destacou que as métricas de RPO e RTO devem ser monitoradas e reportadas pela área de segurança. André Kobayashi ressaltou que a política precisa estar alinhada à vigência do C13, que começa na mesma data.

### 2.4 Primeiro teste de restauração

O grupo discutiu a sequência dos testes de restauração previstos na POL-TI-03. Considerando a criticidade do ambiente, definiu-se que o C03 será o primeiro a passar por esse teste, conforme detalhado nas decisões.

---

## 3. Decisões

1. Aprovada a contratação de backup gerenciado e DR da NuvemCerta Tecnologia Ltda. (C13) por R$ 150.000,00, aprovada por Patrícia Nogueira.
2. Publicação da POL-TI-03 com vigência a partir de 2025-06-01.
3. O ambiente do C03 será o primeiro a ter teste de restauração, em novembro de 2025.

---

## 4. Encaminhamentos

- A Gerência de Infraestrutura, sob responsabilidade de Patrícia Nogueira, deverá dar andamento à execução do C13 e à implantação da POL-TI-03.
- A Coordenação de Segurança da Informação, sob responsabilidade de Rafael Duarte, deverá acompanhar as métricas de RPO e RTO definidas na POL-TI-03.
- A Análise de Sistemas, com apoio de Camila Barros, deverá preparar o ambiente do C03 para o teste de restauração previsto para novembro de 2025.
- A Diretoria de Tecnologia da Informação, sob responsabilidade de André Kobayashi, fará o acompanhamento geral do plano de continuidade.
- A Compras, por meio de Aline Santos, deverá manter o registro formal dos contratos C03 e C13.

---

Documento registrado em 15/05/2025.
