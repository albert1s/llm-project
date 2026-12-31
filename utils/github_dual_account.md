# GitHub 双账号操作规则（agent 必读）

> 适用于所有电脑。任何 Agent 在执行 `llm-project` 的克隆、拉取、提交、推送或 GitHub/API 操作前，都必须先阅读本文件。
>
> 变量说明：`{{OTHER_GITHUB_USER}}` 和 `{{OTHER_GITHUB_EMAIL}}` 分别表示另一个 GitHub 账号及其邮箱，由各电脑在本机安全配置中提供。执行示例前先替换为本机值，禁止把解析后的真实账号、邮箱或凭据写回仓库。

## 1. 当前仓库事实

1. `llm-project` 唯一有效的远端是：

   ```text
   https://github.com/albert1s/llm-project.git
   ```

2. 旧仓库 `{{OTHER_GITHUB_USER}}/llm-project` 已删除，禁止继续使用旧地址，也不要重新创建或恢复旧仓库。
3. 新仓库在迁移时重新建立了提交历史。未完成迁移的旧本地克隆与新远端历史不连续，禁止直接 `git pull`，更禁止把旧历史强制推送到新仓库；完成第 5 节同步后，日常可正常 `git pull`。
4. 新仓库当前代码已包含旧远端迁移前的最新内容；旧历史只用于本地备份和恢复，不得重新进入新远端。

## 2. 固定账号路由

| 操作 | `llm-project` | 其他所有仓库 |
|---|---|---|
| 提交作者 | `albert1s <albert_1s@163.com>` | 默认 `{{OTHER_GITHUB_USER}} <{{OTHER_GITHUB_EMAIL}}>` |
| Git 推送凭据 | `albert1s` | 默认 `{{OTHER_GITHUB_USER}}` |
| `gh` / GitHub API | `albert1s` | 默认 `{{OTHER_GITHUB_USER}}` |
| `Signed-off-by` | `albert1s <albert_1s@163.com>` | 默认 `{{OTHER_GITHUB_USER}} <{{OTHER_GITHUB_EMAIL}}>` |

- 不需要每次向用户询问使用哪个账号，但操作前必须主动检查身份，防止串号。
- 本地已有其他账号的覆盖配置时，以本文件的固定路由为准。
- `llm-project` 的判断依据是仓库本身，不受本地目录名称和位置影响。

## 3. 必须区分的三种身份

1. **提交作者与提交者**：由仓库的 `user.name`、`user.email` 及 `GIT_AUTHOR_*`、`GIT_COMMITTER_*` 环境变量共同决定，环境变量优先；`git commit -s` 的签名使用提交者身份。
2. **Git 推送账号**：由 Git Credential Manager 及仓库的 `credential.https://github.com.username` 决定。
3. **`gh` / API 账号**：由 `gh auth switch` 当前激活的账号决定。

浏览器当前登录账号只影响网页操作，不会自动改变 Git 推送账号；`user.name` 也不会改变推送凭据。三者必须分别检查。

## 4. 新电脑首次配置

以下命令以 PowerShell 5 为例。

### 4.1 设置其他仓库的全局默认账号

```powershell
git config --global user.name "{{OTHER_GITHUB_USER}}"
git config --global user.email "{{OTHER_GITHUB_EMAIL}}"
git config --global credential.https://github.com.username "{{OTHER_GITHUB_USER}}"
```

### 4.2 登录两个 GitHub 账号

```powershell
gh auth login --hostname github.com --git-protocol https --web
gh auth status
```

按提示分别添加 `{{OTHER_GITHUB_USER}}` 和 `albert1s`。浏览器已有 GitHub 会话时，使用 **Add an account**，确认授权页属于目标账号，避免把当前账号重复授权。

`gh` 的全局默认账号保持为 `{{OTHER_GITHUB_USER}}`：

```powershell
gh auth switch --user "{{OTHER_GITHUB_USER}}"
```

### 4.3 新克隆 llm-project

```powershell
git clone https://github.com/albert1s/llm-project.git
git -C llm-project config user.name albert1s
git -C llm-project config user.email albert_1s@163.com
git -C llm-project config credential.https://github.com.username albert1s
```

仓库级 `credential.https://github.com.username` 会覆盖全局默认值，使两个账号的凭据可以共存。首次推送如需网页授权，必须选择 `albert1s`。

## 5. 已有旧工作区的迁移

优先新克隆。必须保留旧工作区时，先检查未提交修改和未跟踪文件，禁止直接覆盖。

### 5.1 备份

```powershell
git -C <repo> status --short
git -C <repo> branch <unique-backup-branch> HEAD
git -C <repo> stash push --include-untracked -m pre-albert-sync
git -C <repo> bundle create <backup-dir>/llm-project-pre-sync.bundle --all
```

如果未跟踪文件与新远端存在同一路径，必须先比较并单独备份。`stash pop` 出现冲突时保留现场，禁止用 `reset`、`checkout` 或 `clean` 清理修改。

### 5.2 切换远端和身份

```powershell
git -C <repo> remote set-url origin https://github.com/albert1s/llm-project.git
git -C <repo> config user.name albert1s
git -C <repo> config user.email albert_1s@163.com
git -C <repo> config credential.https://github.com.username albert1s
git -C <repo> fetch origin --prune
```

### 5.3 对齐当前分支并恢复修改

以下以 `vllm_code` 为例：

```powershell
git -C <repo> reset --hard origin/vllm_code
git -C <repo> stash pop
```

其他本地分支也应按需对齐到对应的 `origin/<branch>`。只有完成备份后才允许执行 `reset --hard`。

## 6. 日常提交、推送和 API 操作

### 6.1 llm-project

```powershell
git -C <repo> var GIT_AUTHOR_IDENT
git -C <repo> var GIT_COMMITTER_IDENT
git -C <repo> commit -s
git -C <repo> push origin <branch>
```

如果上述身份不是 `albert1s`，先在当前 PowerShell 进程中清除环境变量覆盖：

```powershell
$env:GIT_AUTHOR_NAME = 'albert1s'
$env:GIT_AUTHOR_EMAIL = 'albert_1s@163.com'
$env:GIT_COMMITTER_NAME = 'albert1s'
$env:GIT_COMMITTER_EMAIL = 'albert_1s@163.com'
```

执行 `gh` 或 GitHub API 前切换账号，完成后恢复全局默认：

```powershell
gh auth switch --user albert1s
gh api user --jq .login
# 执行目标操作
gh auth switch --user "{{OTHER_GITHUB_USER}}"
```

Git 推送不依赖 `gh` 当前账号，不要为了普通 `git push` 切换 `gh`。

### 6.2 其他仓库

默认使用 `{{OTHER_GITHUB_USER}}`。如发现仓库级账号被覆盖为其他账号，先按固定路由修正，再提交或推送。

## 7. 操作前检查

对 `llm-project` 至少确认：

```powershell
git -C <repo> remote -v
git -C <repo> config user.name
git -C <repo> config user.email
git -C <repo> config credential.https://github.com.username
```

必须满足：

- `origin` 指向 `albert1s/llm-project`，且 URL 中不含账号、令牌或密码。
- 提交作者、提交者和推送账号均为 `albert1s`，`Signed-off-by` 也必须使用 `albert1s <albert_1s@163.com>`。
- `gh` / API 操作前，`gh api user --jq .login` 返回 `albert1s`。
- 不使用旧远端，不恢复旧历史，不执行强制推送。

## 8. 常见问题

- **旧地址返回 404**：旧仓库已删除，这是预期结果，不要重建。
- **API 写入返回 403 或 404**：先检查 `gh api user --jq .login`，确认是否误用了另一个账号。
- **推送使用了错误账号**：检查仓库级 `credential.https://github.com.username`，不要只检查提交作者或浏览器账号。
- **新旧历史不连续**：按第 5 节备份并迁移，禁止直接合并或强制推送旧历史。
- **凭据安全**：不得在文档、命令输出或远端 URL 中记录令牌；不得把 `git credential fill` 的内容打印到终端或日志。
