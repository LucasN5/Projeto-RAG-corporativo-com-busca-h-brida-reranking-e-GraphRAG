---
doc_id: "manual-pol-ti-03"
tipo: "manual"
titulo: "Manual de procedimento — Política de Backup e Recuperação de Desastres"
entidades: ["C13", "P10", "POL-TI-03"]
data: 2025-06-01
---

# Manual de Procedimento — Política de Backup e Recuperação de Desastres

**Código:** POL-TI-03
**Versão:** 1.0
**Vigência:** 01/06/2025 (1 de junho de 2025)
**Área:** Tecnologia da Informação
**Responsável pela política:** Patrícia Nogueira, Gerente de Infraestrutura
**Gestor da área:** André Kobayashi

---

## 1. Objetivo

Este manual orienta os colaboradores da Nexora Logística S.A. na aplicação da Política POL-TI-03 (versão 1.0), que estabelece as regras para backup de sistemas e para recuperação em caso de desastre. O objetivo é garantir que os dados dos sistemas críticos possam ser restaurados dentro dos limites definidos pela política.

## 2. Abrangência

Aplica-se a todos os colaboradores que administram, utilizam ou dão suporte a sistemas críticos da empresa, bem como às equipes responsáveis pela execução e acompanhamento dos backups.

## 3. Regras da política

As regras abaixo devem ser conhecidas e observadas por todos os envolvidos:

1. **Backup diário** de todos os sistemas críticos, executado pelo serviço contratado no C13.
2. **Retenção** dos backups por **35 dias**.
3. **RPO de 24 horas** e **RTO de 8 horas** para sistemas críticos.
4. **Teste de restauração semestral.**

## 4. Procedimento passo a passo

### Etapa 1 — Inventário de sistemas críticos
**Responsável:** Equipe de Infraestrutura, sob coordenação da Gerente de Infraestrutura.
1. Manter a lista atualizada dos sistemas classificados como críticos.
2. Garantir que cada sistema da lista esteja incluído na rotina de backup diário.

### Etapa 2 — Acompanhamento da execução diária do backup
**Responsável:** Equipe de Infraestrutura.
1. Verificar diariamente se o backup dos sistemas críticos foi executado pelo serviço contratado no C13.
2. Em caso de falha, registrar o incidente e acionar o responsável pela execução junto ao fornecedor, conforme o C13.
3. Confirmar a conclusão da rotina antes do encerramento do expediente de operações.

### Etapa 3 — Controle de retenção
**Responsável:** Equipe de Infraestrutura.
1. Verificar que os backups são mantidos pelo período de 35 dias.
2. Eliminar, somente após esse prazo, os backups que excedam a retenção definida, sem comprometer os backups ainda válidos.

### Etapa 4 — Verificação dos indicadores de recuperação
**Responsável:** Gestores dos sistemas críticos, com apoio da Infraestrutura.
1. Conferir se a última cópia disponível de cada sistema crítico atende ao RPO de 24 horas, ou seja, que a perda máxima de dados não ultrapasse 24 horas.
2. Confirmar que o processo de recuperação possa ser concluído em até 8 horas (RTO), conforme o previsto nos planos de continuidade.

### Etapa 5 — Teste de restauração semestral
**Responsável:** Gerente de Infraestrutura (Patrícia Nogueira), com a equipe de Infraestrutura.
1. Programar, a cada semestre, um teste de restauração de sistemas críticos.
2. Executar a restauração em ambiente de teste, sem afetar a operação.
3. Registrar o resultado, tempo observado e eventuais desvios.
4. Encaminhar o registro ao gestor da área (André Kobayashi) e tratar as pendências identificadas.

### Etapa 6 — Ocorrência de desastre
**Responsável:** Gestores dos sistemas afetados e Equipe de Infraestrutura.
1. Comunicar imediatamente a ocorrência à Gerente de Infraestrutura.
2. Iniciar a recuperação a partir do backup mais recente disponível.
3. Acompanhar o tempo de recuperação, buscando concluí-la em até 8 horas.
4. Registrar o incidente, as ações tomadas e o tempo total de recuperação.

## 5. Dúvidas frequentes

**O que é RPO?**
É a quantidade máxima de dados que pode ser perdida, medida em tempo. Na política, é de 24 horas.

**O que é RTO?**
É o tempo máximo para restaurar um sistema após uma interrupção. Na política, é de 8 horas.

**Por quanto tempo os backups são guardados?**
Por 35 dias.

**Com que frequência os backups são feitos?**
Diariamente, para todos os sistemas críticos.

**Com que frequência os testes de restauração são feitos?**
Semestralmente.

**Quem executa os backups?**
O serviço contratado no C13.

## 6. Contato

**Responsável pela política:** Patrícia Nogueira, Gerente de Infraestrutura — Tecnologia da Informação
**Gestor da área:** André Kobayashi

Dúvidas sobre este manual devem ser encaminhadas à Gerente de Infraestrutura.
