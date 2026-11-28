<script setup lang="ts">
import { onMounted, reactive, ref } from 'vue'
import { ElMessage, ElMessageBox } from 'element-plus'
import { deleteConversationAPI } from '../../apis/history'
import { createMemory, getMemories, getMemory, getMemorySource, getMemoryJobs, getMemoryPreferences, retryMemoryJob, saveMemoryPreferences, updateMemory, type MemoryItem, type MemoryJob, type MemoryPreferences } from '../../apis/memory'

const pref = reactive<MemoryPreferences>({read_enabled:true,write_enabled:true,scope:'user'})
const items = ref<MemoryItem[]>([]), jobs = ref<MemoryJob[]>([]), total = ref(0), page = ref(1), jobPage = ref(1)
const busy = ref(false), error = ref(''), selected = ref<MemoryItem>(), showDetail = ref(false), showCreate = ref(false)
const sourceText = ref('')
const filter = reactive({status:'active',scope:'',type:'',entity_key:''})
const form = reactive({value:'',predicate:'',entity_key:'user:self',scope:'user',conversation_id:'',type:'semantic'})
const labels:Record<string,string> = {active:'有效',needs_review:'待确认',candidate:'候选',expired:'失效',deleted:'已删除',rejected:'已拒绝',pending:'等待',running:'处理中',completed:'完成',failed:'失败',semantic:'语义',episodic:'情景',procedural:'流程建议',user:'同一用户跨会话',conversation:'当前会话'}
const message = (e:any) => typeof e.response?.data?.detail === 'string' ? e.response.data.detail : e.message || '操作失败'
async function load() {
  busy.value=true; error.value=''
  try {
    const [a,b,c] = await Promise.all([getMemories({...filter,offset:(page.value-1)*20,limit:20}), getMemoryPreferences(),getMemoryJobs((jobPage.value-1)*30)])
    items.value=a.data.data.items; total.value=a.data.data.total; Object.assign(pref,b.data.data); jobs.value=c.data.data
  } catch(e) { error.value=message(e) } finally { busy.value=false }
}
async function savePreferences() {
  busy.value=true
  try { await saveMemoryPreferences({...pref}); ElMessage.success('记忆设置已保存'); await load() }
  catch(e) { error.value=message(e) } finally { busy.value=false }
}
async function detail(item:MemoryItem) {
  try { sourceText.value=''; selected.value=(await getMemory(item.id)).data.data; showDetail.value=true }
  catch(e) { error.value=message(e) }
}
async function showSource(source:Record<string,unknown>) {
  if(!selected.value||!source.message_id) return
  try { const data=(await getMemorySource(selected.value.id,String(source.message_id))).data.data; sourceText.value=`${data.role} · 消息 ${data.seq}\n${data.content}` }
  catch(e) { error.value=message(e) }
}
async function deleteSource(source:Record<string,unknown>) {
  if(!source.conversation_id) return
  try {
    await ElMessageBox.confirm('将删除整个来源会话、原始消息和工具结果，已提取的长期记忆会保留。需要遗忘时请单独删除记忆条目。','删除来源会话',{type:'warning',confirmButtonText:'确定',cancelButtonText:'取消'})
    const result=await deleteConversationAPI(String(source.conversation_id))
    if(result.data.status_code!==200) throw new Error(result.data.status_message||'删除失败')
    sourceText.value=''; ElMessage.success('来源会话已删除，工具原文将在后台清理'); await load()
  } catch(e) { if(e!=='cancel'&&e!=='close') error.value=message(e) }
}
async function act(item:MemoryItem, action:string) {
  try {
    let value:string|undefined
    if(action==='delete') await ElMessageBox.confirm('删除后各会话立即停止使用此记忆。原聊天记录保留，记忆版本正文和索引将清理。','删除记忆',{confirmButtonText:'确定',cancelButtonText:'取消'})
    if(action==='update') value=(await ElMessageBox.prompt('输入纠正后的事实，保持原有实体、属性与范围。','修改记忆',{inputValue:item.value,confirmButtonText:'确定',cancelButtonText:'取消',inputValidator:(v:string)=>!!v.trim()||'内容不能为空'})).value
    await updateMemory(item,action,value); showDetail.value=false; await load(); ElMessage.success('操作已保存')
  } catch(e) { if(e!=='cancel'&&e!=='close') error.value=message(e) }
}
async function add() {
  if(!form.value.trim()||!form.predicate.trim()||(form.scope==='conversation'&&!form.conversation_id.trim())) { ElMessage.warning('请填写事实、属性和所需会话 ID'); return }
  busy.value=true
  try { await createMemory({...form}); showCreate.value=false; form.value=''; await load(); ElMessage.success('已保存记忆') }
  catch(e) { error.value=message(e) } finally { busy.value=false }
}
async function retry(job:MemoryJob) { try { await retryMemoryJob(job.id); await load() } catch(e) { error.value=message(e) } }
onMounted(load)
</script>
<template>
  <main class="memory-page" v-loading="busy">
    <header><div><h1>长期记忆</h1><p>同一账号可跨会话、跨助手复用；只加载与当前问题适用的事实。</p></div><router-link to="/profile">返回个人中心</router-link></header>
    <el-alert v-if="error" :title="error" type="error" :closable="false" show-icon/><el-button @click="load">刷新</el-button>
    <section><h2>读写设置</h2><div class="settings"><label>使用记忆 <el-switch v-model="pref.read_enabled"/></label><label>生成记忆 <el-switch v-model="pref.write_enabled"/></label><label>默认范围 <el-select v-model="pref.scope"><el-option label="同一用户跨会话" value="user"/><el-option label="仅当前会话" value="conversation"/></el-select></label><el-button type="primary" @click="savePreferences">保存设置</el-button></div><p>关闭生成后，已发送但尚未提交的抽取任务也不会写入；重新开启不会自动补写禁止期间的消息。</p></section>
    <section><div class="toolbar"><h2>记忆条目</h2><el-button type="primary" @click="showCreate=true">新增记忆</el-button></div>
      <div class="filters"><el-select v-model="filter.status" aria-label="状态" @change="page=1;load()"><el-option v-for="v in ['active','needs_review','candidate','expired','deleted','rejected']" :key="v" :value="v" :label="labels[v]"/></el-select><el-select v-model="filter.type" clearable placeholder="全部分类" @change="page=1;load()"><el-option v-for="v in ['semantic','episodic','procedural']" :key="v" :value="v" :label="labels[v]"/></el-select><el-select v-model="filter.scope" clearable placeholder="全部范围" @change="page=1;load()"><el-option value="user" label="用户"/><el-option value="conversation" label="会话"/></el-select><el-input v-model="filter.entity_key" placeholder="实体，如 user:self" @change="page=1;load()"/></div>
      <el-table :data="items"><el-table-column label="内容" min-width="260"><template #default="{row}"><strong>{{row.predicate}}</strong><p>{{row.value || '正文已清理'}}</p></template></el-table-column><el-table-column label="分类 / 范围" width="180"><template #default="{row}">{{labels[row.type]}} / {{labels[row.scope]}}</template></el-table-column><el-table-column label="状态 / 版本" width="130"><template #default="{row}">{{labels[row.status]}} · v{{row.version}}</template></el-table-column><el-table-column label="操作" width="240"><template #default="{row}"><el-button link @click="detail(row)">来源与历史</el-button><template v-if="row.status!=='deleted'"><el-button link @click="act(row,'update')">修改</el-button><el-button link type="danger" @click="act(row,'delete')">删除</el-button></template><template v-if="['candidate','needs_review'].includes(row.status)"><el-button link @click="act(row,'confirm')">确认</el-button><el-button link @click="act(row,'reject')">拒绝</el-button></template></template></el-table-column></el-table>
      <el-pagination v-model:current-page="page" :page-size="20" :total="total" layout="prev,pager,next,total" @current-change="load"/>
    </section>
    <section><h2>后台处理</h2><el-table :data="jobs"><el-table-column prop="kind" label="任务"/><el-table-column prop="reason" label="触发原因"/><el-table-column label="源范围"><template #default="{row}">{{row.start_seq}}–{{row.end_seq}}</template></el-table-column><el-table-column label="状态"><template #default="{row}">{{labels[row.status]||row.status}} {{row.error}}</template></el-table-column><el-table-column label="操作"><template #default="{row}"><el-button v-if="row.status==='failed'" link @click="retry(row)">重试</el-button></template></el-table-column></el-table><div class="toolbar"><el-button :disabled="jobPage===1" @click="jobPage--;load()">上一页任务</el-button><el-button :disabled="jobs.length<30" @click="jobPage++;load()">下一页任务</el-button></div></section>
    <el-dialog v-model="showDetail" title="来源、版本与清理状态" width="min(760px,95vw)"><template v-if="selected"><p>实体：{{selected.entity_key}} · 范围：{{labels[selected.scope]}} {{selected.scope_id}}</p><p>清理状态：{{selected.purge_status}}</p><div v-for="(source,index) in selected.sources" :key="index"><el-button v-if="source.message_id" link @click="showSource(source)">查看来源消息 {{source.seq || source.message_id}}</el-button><el-button v-if="source.conversation_id" link type="danger" @click="deleteSource(source)">删除来源会话</el-button></div><pre v-if="sourceText">{{sourceText}}</pre><pre>{{JSON.stringify(selected.sources,null,2)}}</pre><pre>{{JSON.stringify(selected.history,null,2)}}</pre></template></el-dialog>
    <el-dialog v-model="showCreate" title="新增长期记忆" width="min(620px,95vw)"><el-form label-position="top"><el-form-item label="事实内容"><el-input v-model="form.value" type="textarea" :rows="4" maxlength="4000"/></el-form-item><el-form-item label="属性（同一属性更新同一事实，如 preferred_language）"><el-input v-model="form.predicate"/></el-form-item><el-form-item label="实体"><el-input v-model="form.entity_key"/></el-form-item><el-form-item label="分类"><el-select v-model="form.type"><el-option label="语义事实" value="semantic"/><el-option label="情景经历" value="episodic"/><el-option label="流程建议（待确认）" value="procedural"/></el-select></el-form-item><el-form-item label="作用范围"><el-select v-model="form.scope"><el-option label="同一用户跨会话" value="user"/><el-option label="仅当前会话" value="conversation"/></el-select></el-form-item><el-form-item v-if="form.scope==='conversation'" label="会话 ID"><el-input v-model="form.conversation_id"/></el-form-item></el-form><template #footer><el-button @click="showCreate=false">取消</el-button><el-button type="primary" :loading="busy" @click="add">保存</el-button></template></el-dialog>
  </main>
</template>
<style scoped>
.memory-page{padding:32px;max-width:1400px;margin:auto;height:100%;overflow:auto;color:#34445c}header,.toolbar,.settings,.filters{display:flex;align-items:center;justify-content:space-between;gap:16px;flex-wrap:wrap}h1{font-size:26px}h2{font-size:18px}p{line-height:1.7;color:#63718a}section{padding:24px;border:1px solid #e4eaf3;border-radius:16px;background:white;margin:20px 0}.settings label{display:flex;align-items:center;gap:10px;white-space:nowrap}.settings .el-select{width:190px}.filters{margin:16px 0}.filters>*{width:200px}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#f5f7fa;padding:12px}.el-pagination{margin-top:16px}
</style>
