# IAM policies

Reference policies for the roles named in `config.example.env`. Replace the
`${...}` placeholders with your values before creating them. Each role trusts
`ecs-tasks.amazonaws.com`.

| Role | Managed policy | Inline policy |
|---|---|---|
| Execution role (pulls images, writes logs, reads secrets) | `AmazonECSTaskExecutionRolePolicy` | `execution-secrets.json` |
| API task role | | `api-task.json` |
| Worker task role | | `worker-task.json` |
| Migrate task role | | none: it connects with the RDS master password |
| Web task role | | none |

`${DB_RESOURCE_ID}` is the instance's (or cluster's) resource id, `db-...`, not
its name. If the secrets use a customer-managed KMS key, also allow
`kms:Decrypt` on it in `execution-secrets.json`.
