import { createRequire } from 'node:module';
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
const require = createRequire(join(process.cwd(), 'package.json'));
const { chromium } = require(process.argv[2] || 'playwright-core');
const session = JSON.parse(readFileSync(0, 'utf8'));
const browser = await chromium.launch({ channel: 'chrome', headless: true });
const page = await browser.newPage({ viewport: { width: 1500, height: 1100 } });
const checks = [];
const errors = [];
page.on('pageerror', error => errors.push(error.name));
const api = await browser.newContext({ extraHTTPHeaders: { Authorization: `Bearer ${session.token}` } });
const request = api.request;
const url = 'http://127.0.0.1:17860/api/v1';
async function data(path) { return (await (await request.get(url + path)).json()).data; }
async function until(check) {
  const deadline = Date.now() + 10000;
  while (!await check()) {
    if (Date.now() > deadline) throw new Error('AssertionTimeout');
    await new Promise(resolve => setTimeout(resolve, 100));
  }
}
try {
  await page.goto('http://127.0.0.1:18091/login');
  await page.evaluate(session => {
    localStorage.setItem('token', session.token);
    localStorage.setItem('userInfo', JSON.stringify({ id: session.user_id, username: 'memory_browser_test' }));
  }, session);
  await page.goto('http://127.0.0.1:18091/profile/memory');
  await page.locator('.memory-page h1').waitFor();
  await until(async () => (await data('/memory/preferences')).scope === 'user');
  checks.push('user_scope_default');
  await page.getByRole('button', { name: '新增记忆', exact: true }).click();
  const dialog = page.locator('.el-dialog:visible');
  await dialog.locator('textarea').fill('喜欢中文技术解释');
  await dialog.locator('input').first().fill('preferred_language');
  await dialog.getByRole('button', { name: '保存', exact: true }).click();
  await page.getByText('喜欢中文技术解释', { exact: true }).waitFor();
  checks.push('create_memory_ui');
  await page.getByRole('button', { name: '修改', exact: true }).click();
  await page.locator('.el-message-box input').fill('偏好英文回答');
  await page.locator('.el-message-box').getByRole('button', { name: '确定', exact: true }).click();
  await page.getByText('偏好英文回答', { exact: true }).waitFor();
  await until(async () => (await data('/memory/items?status=active')).items[0].version === 2);
  checks.push('update_memory_ui_and_version');
  await page.getByRole('button', { name: '来源与历史', exact: true }).click();
  await dialog.getByText(/喜欢中文技术解释/).waitFor();
  await dialog.locator('.el-dialog__headerbtn').click();
  checks.push('revision_history_ui');
  await page.locator('.settings .el-switch').nth(1).click();
  await page.getByRole('button', { name: '保存设置', exact: true }).click();
  await until(async () => !(await data('/memory/preferences')).write_enabled);
  checks.push('write_switch_ui');
  await page.getByRole('button', { name: '删除', exact: true }).click();
  await page.locator('.el-message-box').getByRole('button', { name: '确定', exact: true }).click();
  await until(async () => !(await data('/memory/items?status=active')).total);
  checks.push('delete_memory_ui');
  const advice = (await (await request.post(url + '/memory/items', { data: {
    value: '先检查接口返回', predicate: 'debug_steps', type: 'procedural'
  } })).json()).data;
  await page.locator('.filters .el-select').first().click();
  await page.getByRole('option', { name: '待确认', exact: true }).click();
  await page.getByText('先检查接口返回', { exact: true }).waitFor();
  await page.getByRole('button', { name: '确认', exact: true }).click();
  await until(async () => (await data('/memory/items/' + advice.id)).status === 'active');
  checks.push('review_confirmation_ui');
  await page.screenshot({ path: join(session.work, 'memory-management.png'), fullPage: true });
  if (errors.length) throw new Error('BrowserPageError');
  process.stdout.write(JSON.stringify({ passed: true, checks, browser: browser.version(), database: 'isolated SQLite', model_calls: 0 }));
} catch (error) {
  await page.screenshot({ path: join(session.work, 'failure.png'), fullPage: true });
  process.stdout.write(JSON.stringify({ passed: false, checks, error_type: error.name, error_message: error.message.slice(0, 1500), page_errors: errors }));
  process.exitCode = 1;
} finally {
  await api.close();
  await browser.close();
}
