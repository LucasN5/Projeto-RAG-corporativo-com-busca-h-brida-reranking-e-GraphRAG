---
doc_id: "comunicado-m08"
tipo: "comunicado"
titulo: "Comunicado — decisões da reunião M08"
entidades: ["C03", "C13", "M08", "P09", "P10", "P11", "P12", "P16", "POL-TI-03"]
data: 2025-05-18
---

# Comunicado: decisões da reunião M08

**Para:** Todos os colaboradores da Nexora Logística S.A.
**De:** Diretoria de Tecnologia da Informação
**Data:** 18/05/2025
**Assunto:** Decisões da reunião M08 (Plano de continuidade de TI)

---

## 1. Contexto

Em 15/05/2025 (15 de maio de 2025), realizou-se a reunião **M08**, dedicada ao **Plano de continuidade de TI**. O objetivo foi revisar a estratégia de proteção, backup e recuperação de desastres dos sistemas corporativos da Nexora, que sustentam as operações de transporte rodoviário de cargas e de armazenagem.

## 2. Participantes

A reunião contou com a seguinte participação:

- **André Kobayashi**, Diretor de Tecnologia da Informação
- **Patrícia Nogueira**, Gerente de Infraestrutura (subordinada a André Kobayashi)
- **Rafael Duarte**, Coordenador de Segurança da Informação (subordinado a André Kobayashi)
- **Camila Barros**, Analista de Sistemas (subordinada a Patrícia Nogueira)
- **Aline Santos**, Analista de Compras (subordinada a Renata Carvalho, da área de Compras)

## 3. Contratos discutidos

Foram analisados dois contratos com a **NuvemCerta Tecnologia Ltda.**, fornecedora de hospedagem em nuvem, backup e recuperação de desastres:

| Contrato | Descrição | Valor | Vigência | Área gestora |
|---|---|---|---|---|
| **C03** | Hospedagem em nuvem dos sistemas corporativos (ERP, WMS e portal de clientes) | R$ 1.320.000,00 | 01/04/2024 a 31/03/2027 (36 meses) | Tecnologia da Informação |
| **C13** | Serviço de backup gerenciado e recuperação de desastres (DR) | R$ 150.000,00 | 01/06/2025 a 31/05/2027 (24 meses) | Tecnologia da Informação |

O contrato **C03** tem como aprovador **Carlos Eduardo Lima**, Diretor Financeiro (CFO). O contrato **C13** tem como aprovadora **Patrícia Nogueira**, Gerente de Infraestrutura.

## 4. Política discutida

A **POL-TI-03 – Política de Backup e Recuperação de Desastres**, versão 1.0, de responsabilidade de Patrícia Nogueira, estabelece as seguintes regras para os sistemas críticos:

- Backup diário de todos os sistemas críticos, executado pelo serviço contratado no C13.
- Retenção dos backups por 35 dias.
- RPO de 24 horas e RTO de 8 horas.
- Teste de restauração semestral.

## 5. Decisões

Ficam formalizadas as seguintes decisões da reunião M08:

1. **Aprovação da contratação do C13.** Foi aprovada a contratação do serviço de backup gerenciado e de recuperação de desastres (DR) da NuvemCerta Tecnologia Ltda., no valor de R$ 150.000,00, aprovada por Patrícia Nogueira.
2. **Publicação da POL-TI-03.** A política de backup e recuperação de desastres será publicada na versão 1.0, com vigência a partir de 01/06/2025 (1 de junho de 2025).
3. **Primeiro teste de restauração.** O ambiente do contrato **C03** será o primeiro a passar por teste de restauração, previsto para novembro de 2025.

## 6. Próximos passos e orientações

- As áreas envolvidas devem considerar a **POL-TI-03** a partir de 01/06/2025, especialmente as equipes responsáveis pelos sistemas críticos.
- A Gerência de Infraestrutura coordenará a transição do backup para o serviço contratado no **C13**, com início de vigência em 01/06/2025.
- O cronograma de testes de restauração seguirá a periodicidade semestral definida na POL-TI-03, com o primeiro teste no ambiente do **C03** em novembro de 2025.
- Dúvidas sobre este comunicado devem ser encaminhadas à Gerência de Infraestrutura da área de Tecnologia da Informação.

Agradecemos a colaboração de todos na implementação do plano de continuidade de TI.

**Diretoria de Tecnologia da Informação**
Nexora Logística S.A. – Campinas/SP
