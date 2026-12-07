import { expect, test, type Page } from '@playwright/test'

const HEALTHY = { version: 'test', database: 'ok' }

const ANSWERED = {
  status: 'answered',
  answer: 'Thar Transport Services has the highest late-delivery rate at 38.32%.',
  sql: "SELECT t.name, round(100.0 * avg(late), 2) AS late_delivery_rate_pct FROM shipments s JOIN transporters t USING (transporter_id) GROUP BY t.name",
  columns: ['transporter_name', 'late_delivery_rate_pct', 'total_delivered'],
  rows: [
    ['Thar Transport Services', 38.32, 5725],
    ['Aravalli Haulage', 24.01, 6721],
  ],
  row_count: 2,
  truncated: false,
  stats: { model: 'gpt-6-luna', llm_calls: 3, sql_attempts: 1, failed_queries: 0, tokens: 5000, seconds: 3.2 },
}

async function mockApi(page: Page, ask: object | { status: number; body: object }, health: object | null = HEALTHY) {
  await page.route('**/api/health', (route) =>
    health ? route.fulfill({ json: health }) : route.fulfill({ status: 503, body: 'down' }),
  )
  await page.route('**/api/ask', (route) =>
    'body' in ask && 'status' in ask && typeof ask.status === 'number'
      ? route.fulfill({ status: ask.status, json: ask.body })
      : route.fulfill({ json: ask }),
  )
}

test('example question shows the answer, a readable table and the SQL', async ({ page }) => {
  await mockApi(page, ANSWERED)
  await page.goto('/')
  await expect(page.getByText('synthetic data')).toBeVisible()

  await page.getByRole('button', { name: 'Which transporter has the highest late-delivery rate?' }).click()

  await expect(page.getByText('Answered')).toBeVisible()
  await expect(page.getByText(ANSWERED.answer)).toBeVisible()
  await expect(page.getByRole('columnheader', { name: 'Late delivery rate pct' })).toBeVisible()
  await expect(page.getByRole('cell', { name: '6,721' })).toBeVisible() // Indian number format
  await expect(page.getByText('2 rows')).toBeVisible()

  const sql = page.getByText('SELECT t.name')
  await expect(sql).toBeHidden()
  await page.getByText('Show the SQL behind this answer').click()
  await expect(sql).toBeVisible()
})

test('typed question is sent with Enter and the box clears', async ({ page }) => {
  await mockApi(page, ANSWERED)
  await page.goto('/')
  const box = page.getByLabel('Your question')
  await box.fill('Who is late most often?')
  await box.press('Enter')
  await expect(page.getByText('Who is late most often?')).toBeVisible()
  await expect(page.getByText(ANSWERED.answer)).toBeVisible()
  await expect(box).toHaveValue('')
})

test('a refused request explains that the app is read-only and shows no table', async ({ page }) => {
  await mockApi(page, {
    ...ANSWERED, status: 'refused', answer: 'I can only read data.', sql: null, columns: [], rows: [], row_count: 0,
  })
  await page.goto('/')
  await page.getByLabel('Your question').fill('Delete all cancelled orders')
  await page.getByRole('button', { name: 'Ask' }).click()
  await expect(page.getByText('Not allowed')).toBeVisible()
  await expect(page.getByText('It never changes or deletes anything')).toBeVisible()
  await expect(page.getByRole('table')).toHaveCount(0)
})

test('rate limit message from the server is shown with a retry button', async ({ page }) => {
  await mockApi(page, { status: 429, body: { detail: 'Please wait about 30 seconds and try again.' } })
  await page.goto('/')
  await page.getByLabel('Your question').fill('Anything')
  await page.getByRole('button', { name: 'Ask' }).click()
  await expect(page.getByText('Please wait about 30 seconds and try again.')).toBeVisible()
  await expect(page.getByRole('button', { name: 'Try again' })).toBeVisible()
})

test('a banner warns when the server is unreachable', async ({ page }) => {
  await mockApi(page, ANSWERED, null)
  await page.goto('/')
  await expect(page.getByRole('alert')).toContainText("Can't reach the LogiQuery server")
})
