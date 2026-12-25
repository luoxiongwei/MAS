<script setup>
import { computed, onMounted, onUnmounted, ref } from 'vue'

const statement = ref('')
const files = ref([])
const editor = ref(null)
const error = ref('')
const loadingExample = ref(false)
const sending = ref(false)
const matter = ref('')
const job = ref(null)
const workflow = ref(null)
const answer = ref('')
const stages = { running: '检索、分析与起草中', awaiting_answer: '请补充事实', failed: '运行中断',
  draft_ready: '工作稿已生成', draft_with_gaps: '工作稿已生成，部分依据待核', draft_incomplete: '工作稿不完整' }
let timer

const template = `项目与背景：【合同签订日期、承包范围、计划开工日期及当时已知条件】。

关键事件：【日期或期间】发生【具体事件及起因】。发包方【采取的行动或未完成的事项】；我方【实际回应】。造成【对工期、价款或质量的影响】。可核对【合同条款、通知、回执或附件】。请按时间顺序补写其余事件。

争议和诉求：【双方各自主张和尚待解决的问题】。`
const example = '发包人签约时尚未取得规划许可证，书面承诺在开工前补办，承包人依据承诺签约。开工后主管部门下达停工通知，承包人疏散闲置人员和机械，发函要求恢复施工条件。已完工程量经双方签认，发包人逾期未按约支付工程价款，承包人已发出书面催告。发包人随后提出部分工程质量异议，承包人提交检测记录并要求安排检查验收。发包人提出扣留质量保证金，承包人要求说明扣留依据，并表示会按约履行保修。承包人请求核查停工、价款及质量保证金争议。'
const labels = {
  parse_document: '解析附件', read_document: '查阅原文', extract_facts: '提取事实和关键词',
  split_clauses: '切分合同', link_references: '识别条款互引', embed_and_index: '建立合同索引',
  submit_intake: '交付前台产物', validate_schema: '校验交付格式',
}
const statuses = { queued: '已受理 · 等待启动', running: '前台处理中', completed: '前台处理完成',
  partial: '已交付 · 有待核项', failed: '处理失败', saved: '材料已保存 · 模型未配置' }
const statusLabel = computed(() => statuses[job.value?.status] || '等待提交')
const busy = computed(() => sending.value || workflow.value?.status === 'running' || ['queued', 'running'].includes(job.value?.status))
const result = computed(() => job.value?.result)

async function addExample() {
  if (statement.value || files.value.length) return
  loadingExample.value = true
  try {
    const response = await fetch('/api/example-contract')
    if (!response.ok) throw new Error('示例附件暂时无法加载。')
    const blob = await response.blob()
    statement.value = example
    files.value = [new File([blob], '示例施工合同.docx', { type: blob.type })]
    error.value = ''
  } catch (failure) {
    error.value = failure.message
  } finally {
    loadingExample.value = false
  }
}

function insertTemplate() {
  if (statement.value.includes(template)) return
  const text = [statement.value, template].filter(Boolean).join('\n\n')
  if (text.length > 12000) {
    error.value = '事由接近长度上限，请参考范本补充已有内容。'
    return
  }
  statement.value = text
  editor.value?.focus()
}

function chooseFiles(event) {
  files.value = Array.from(event.target.files)
}

async function runWorkflow(method = 'GET', restart = false) {
  const id = matter.value
  const last = workflow.value
  const replying = !restart && method === 'POST' && last?.status === 'awaiting_answer'
  if (method === 'POST') sending.value = true
  error.value = ''
  clearTimeout(timer)
  try {
    const response = await fetch(`/api/intakes/${id}/workflow?restart=${restart}`, {
      method, cache: 'no-store', headers: { 'Content-Type': 'application/json' },
      body: replying ? JSON.stringify({ text: answer.value.trim(), issue_id: last.issue_id,
        question_id: last.question_id, revision_id: last.revision_id }) : undefined,
    })
    const data = await response.json()
    if (matter.value !== id) return
    if (!response.ok) throw new Error(data.detail || '运行失败，请刷新。')
    workflow.value = data
    if (replying) answer.value = ''
    if (data.status === 'running') timer = setTimeout(() => runWorkflow(), 1500)
  } catch (e) {
    error.value = e.message
    if (method === 'GET' && matter.value === id) timer = setTimeout(() => runWorkflow(), 3500)
  } finally {
    if (method === 'POST') sending.value = false
  }
}

async function poll() {
  if (!matter.value) return
  try {
    const response = await fetch(`/api/intakes/${matter.value}/frontend`, { cache: 'no-store' })
    if (!response.ok) throw new Error('暂时无法读取该事项的处理状态。')
    job.value = await response.json()
    if (['queued', 'running'].includes(job.value.status)) timer = setTimeout(poll, 850)
    else if (result.value) await runWorkflow()
  } catch (failure) {
    error.value = failure.message
    timer = setTimeout(poll, 3000)
  }
}

async function submit() {
  error.value = ''
  if (!statement.value.trim() || !files.value.length) {
    error.value = '请填写索赔事由并添加至少一份相关文件。'
    return
  }
  if (files.value.length > 10 || files.value.some(file => file.size > 50 * 1024 * 1024)) {
    error.value = '最多上传 10 份文件，单份上限 50 MB。'
    return
  }
  sending.value = true
  clearTimeout(timer)
  try {
    const form = new FormData()
    form.append('statement', statement.value)
    for (const file of files.value) form.append('documents', file)
    const response = await fetch('/api/intakes', { method: 'POST', body: form })
    const data = await response.json()
    if (!response.ok) throw new Error(typeof data.detail === 'string' ? data.detail : '受理提交失败。')
    workflow.value = null
    answer.value = ''
    matter.value = data.run_input.matter_id
    history.replaceState(null, '', `?matter=${matter.value}`)
    job.value = { status: 'queued', actions: [] }
    await poll()
  } catch (failure) {
    error.value = failure.message
  } finally {
    sending.value = false
  }
}

onMounted(() => {
  const saved = new URLSearchParams(location.search).get('matter')
  if (saved && /^[a-f0-9]{32}$/.test(saved)) {
    matter.value = saved
    poll()
  }
})
onUnmounted(() => clearTimeout(timer))
</script>

<template>
  <header class="top"><div class="shell brand"><span class="brand-mark" aria-hidden="true"></span>工程索赔工作台</div></header>
  <main class="shell">
    <div class="intro"><h1>新建索赔事项</h1><button type="button" class="secondary" :disabled="busy || loadingExample || !!statement || !!files.length" @click="addExample">载入演示</button></div>
    <div class="workspace">
      <form class="card intake" @submit.prevent="submit">
        <div class="section">
          <label class="heading" for="statement">索赔事由</label>
          <p id="guide">按时间说明事项背景、关键事件、双方行动和影响。已知的通知、回执或附件可在原文中注明。</p>
          <textarea id="statement" ref="editor" v-model="statement" name="statement" maxlength="12000" rows="12" aria-describedby="guide" placeholder="例如交代签约与开工条件，随后写发生了什么、双方如何回应，以及我方诉求。"></textarea>
          <div class="tools"><button type="button" class="text-button" @click="insertTemplate">插入填写范本</button><span>{{ statement.length }} / 12,000</span></div>
        </div>
        <div class="section attachments">
          <label class="heading" for="documents">相关文件</label>
          <p id="limits">PDF、DOCX、JPG、PNG · 最多 10 份 · 单份 50 MB</p>
          <input id="documents" name="documents" type="file" accept=".pdf,.docx,.jpg,.jpeg,.png" multiple aria-describedby="limits" @change="chooseFiles">
          <ul v-if="files.length" class="files"><li v-for="file in files" :key="`${file.name}-${file.size}`"><span>{{ file.name }}</span><small>{{ Math.max(1, Math.round(file.size / 1024)) }} KB</small></li></ul>
        </div>
        <div class="footer"><button type="submit" :disabled="busy || loadingExample">{{ sending ? '正在保存…' : '提交并处理' }}</button><p v-if="error" role="alert" class="error">{{ error }}</p></div>
      </form>

      <aside class="card activity" aria-labelledby="activity-heading">
        <h2 id="activity-heading">前台处理</h2>
        <p class="state" :class="job?.status" role="status">{{ statusLabel }}</p>
        <p v-if="!job" class="hint">提交后查看智能体实际选择的工具、处理进度和交付结果。</p>
        <p v-if="job?.page_progress && busy" class="hint">扫描识别 {{ job.page_progress.page }} / {{ job.page_progress.total }} 页</p>
        <ol v-if="job?.actions?.length" class="timeline">
          <li v-for="(action, index) in job.actions" :key="`${action.name}-${index}`" :class="action.status">
            <span>{{ labels[action.name] || action.name }}</span><small>{{ {ok: '完成', running: '执行中', error: '有缺口', skipped: '未执行'}[action.status] }}</small>
            <p v-if="action.message">{{ action.message }}</p>
          </li>
        </ol>
        <p v-if="job?.message" class="error">{{ job.message }}</p>
        <a v-if="matter" class="receipt" :href="`/api/intakes/${matter}`">查看受理回执</a>
      </aside>
    </div>

    <section v-if="result" class="card results" aria-live="polite">
      <h2>{{ stages[workflow?.status] || '继续索赔分析' }}</h2>
      <p class="hint">启动后会把事由、补充答复和模型读取的相关材料发送给 DeepSeek，产生 API 费用。</p>
      <p v-if="workflow?.message">{{ workflow.message }}</p>
      <template v-if="workflow?.status === 'awaiting_answer'">
        <label for="answer">{{ workflow.question }}</label>
        <p v-if="workflow.error" class="error">{{ workflow.error }}</p>
        <textarea id="answer" v-model="answer" rows="3" placeholder="如实补充即可，不确定的内容可以说明不清楚。"></textarea>
        <button :disabled="busy || !answer.trim()" @click="runWorkflow('POST')">提交答复并继续</button>
      </template>
      <button v-else-if="['saved','failed'].includes(workflow?.status)" :disabled="busy" @click="runWorkflow('POST')">
        {{ workflow.status === 'failed' ? '恢复运行' : '启动双源检索与起草' }}
      </button>
      <a v-if="workflow?.status.startsWith('draft_')" :href="`/api/intakes/${matter}/draft`">下载 Markdown 工作稿</a>
      <a v-if="workflow?.status.startsWith('draft_')" class="receipt" :href="`/api/intakes/${matter}/draft?bundle=true`">下载工作稿与案例附件包</a>
      <p v-if="workflow?.usage" class="hint">累计调用 {{ workflow.usage.calls }} 次 · 已报告 {{ workflow.usage.tokens }} Token</p>
      <button v-if="workflow?.status.startsWith('draft_') || workflow?.status === 'failed'" class="secondary"
        :disabled="busy" @click="runWorkflow('POST', true)">重新运行分析</button>
      <details v-if="workflow?.warnings?.length || workflow?.delivery_issues?.length">
        <summary>查看运行缺口及交付提示</summary>
        <ul><li v-for="w in [...(workflow.warnings || []), ...(workflow.delivery_issues || [])]" :key="w">{{ w }}</li></ul>
      </details>
    </section>
    <section v-if="result" class="card results" aria-labelledby="result-heading">
      <div class="result-title"><h2 id="result-heading">前台产物</h2><span>{{ result.model }}</span></div>
      <dl class="metrics">
        <div><dt>事件组</dt><dd>{{ result.events.length }}</dd></div>
        <div><dt>关键词</dt><dd>{{ result.events.length * 3 }}</dd></div>
        <div><dt>条款区块</dt><dd>{{ result.clause_count }}</dd></div>
        <div v-if="result.parent_count !== undefined"><dt>父块 / 子块</dt><dd>{{ result.parent_count }} / {{ result.child_count }}</dd></div>
        <div><dt>检索快照</dt><dd>{{ result.intake.contract_snapshot_ref ? '已发布' : '未发布' }}</dd></div>
      </dl>
      <p v-if="result.general_terms?.version" class="hint">
        通用条款：{{ result.general_terms.mode === 'matched' ? '文本一致，复用共享版本' : '采用系统默认版本' }}
        · {{ result.general_terms.source_name }} · {{ result.general_terms.version.slice(0, 12) }}
      </p>
      <p v-else-if="result.general_terms?.mode === 'project'" class="hint">通用条款：使用本事项提交的版本。</p>
      <div v-if="result.events.length" class="table-wrap"><table>
        <thead><tr><th scope="col">事件关键词</th><th scope="col">发包方责任线索</th><th scope="col">承包方义务或程序线索</th></tr></thead>
        <tbody v-for="event in result.events" :key="event.event_keyword">
          <tr><td>{{ event.event_keyword }}</td><td>{{ event.employer_responsibility_keyword }}</td><td>{{ event.contractor_obligation_keyword }}</td></tr>
          <tr class="evidence"><td colspan="3"><details><summary>原文与理由</summary><blockquote>{{ event.quote }}</blockquote><p>{{ event.reason }}</p></details></td></tr>
        </tbody>
      </table></div>
      <div v-if="result.intake.gaps.length || result.unresolved_links" class="gaps">
        <h3>待核事项</h3><ul><li v-if="result.unresolved_links">{{ result.unresolved_links }} 处条款互引未定位</li><li v-for="gap in result.intake.gaps" :key="gap">{{ gap }}</li></ul>
      </div>
    </section>
  </main>
</template>
