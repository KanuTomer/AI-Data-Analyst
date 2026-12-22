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

async function askAbout(page: Page, question: string) {
  await page.getByLabel('Your question').fill(question)
  await page.getByRole('button', { name: 'Ask' }).click()
}

test('a first-time visitor sees what it is, where the code is, and that data is invented', async ({ page }) => {
  await mockApi(page, ANSWERED)
  await page.goto('/')
  await expect(page.getByText('An AI agent writes the SQL')).toBeVisible()
  for (const [name, target] of [['Source code', /AI-Data-Analyst$/], ['Test results', /#evaluation$/], ['Safety design', /#security-defence-in-depth$/]] as const)
    await expect(page.getByRole('link', { name })).toHaveAttribute('href', target)
  await expect(page.getByText('The company and its data are invented')).toBeInViewport()
  await expect(page.getByText('Questions are logged')).toBeInViewport()
})

test('example question shows the answer, a readable table and the SQL', async ({ page }) => {
  await mockApi(page, ANSWERED)
  await page.goto('/')
  await page.getByRole('button', { name: 'Which transporter has the highest late-delivery rate?' }).click()

  await expect(page.getByRole('heading', { name: 'Which transporter has the highest late-delivery rate?' })).toBeFocused()
  await expect(page.locator('.answer-text')).toHaveText(ANSWERED.answer)
  await expect(page.getByRole('columnheader', { name: 'Late delivery rate', exact: true })).toBeVisible()
  await expect(page.getByRole('cell', { name: '38.32%' })).toBeVisible()
  await expect(page.getByRole('cell', { name: '6,721' })).toBeVisible() // Indian number format
  await expect(page.getByText('2 rows.')).toBeVisible()
  await expect(page.getByText('gpt-6-luna answered in 3.2 s with 1 query.')).toBeVisible()

  const sql = page.getByLabel('SQL query')
  await expect(sql).toBeHidden()
  await page.getByText('Show the SQL behind this answer').click()
  await expect(sql).toBeVisible()
  expect((await sql.innerText()).split('\n').map((line) => line.split(' ')[0])).toEqual(['SELECT', 'FROM', 'JOIN', 'GROUP'])
})

test('typed question is sent with Enter, and the box clears and keeps focus', async ({ page }) => {
  await mockApi(page, ANSWERED)
  await page.goto('/')
  const box = page.getByLabel('Your question')
  await box.fill('Who is late most often?')
  await box.press('Enter')
  await expect(page.getByRole('heading', { name: 'Who is late most often?' })).toBeVisible()
  await expect(page.locator('.answer-text')).toHaveText(ANSWERED.answer)
  await expect(box).toHaveValue('')
  await expect(box).toBeFocused()
})

for (const viewport of [{ width: 1280, height: 800 }, { width: 390, height: 844 }]) {
  test(`a new answer is not hidden behind the question box at ${viewport.width}px`, async ({ page }) => {
    await page.setViewportSize(viewport)
    await mockApi(page, { status: 429, body: { detail: 'Please wait about 30 seconds and try again.' } })
    await page.goto('/')
    for (let i = 1; i <= 5; i++) {
      await askAbout(page, `Question ${i}`)
      await expect(page.getByRole('button', { name: 'Try again' })).toHaveCount(i)
    }
    const button = (await page.getByRole('button', { name: 'Try again' }).last().boundingBox())!
    const composer = (await page.locator('.composer').boundingBox())!
    expect(button.y + button.height).toBeLessThanOrEqual(composer.y)
    await expect(page.getByRole('heading', { name: 'Question 5' })).toBeInViewport()
    expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true)
  })
}

test('asking a question does not scroll a page that embeds the chat', async ({ page }) => {
  await page.setViewportSize({ width: 1280, height: 900 })
  await mockApi(page, ANSWERED)
  await page.route('**/embed', (route) =>
    route.fulfill({
      contentType: 'text/html',
      body: '<div style="height:150px"></div><iframe src="/" title="chat" width="900" height="650"></iframe><div style="height:3000px"></div>',
    }),
  )
  await page.goto('/embed')
  const chat = page.frameLocator('iframe')
  await chat.locator('main button').first().click()
  await expect(chat.getByText(ANSWERED.answer).first()).toBeInViewport()
  expect(await page.evaluate(() => scrollY)).toBe(0)
})

test('a refused request explains that the app is read-only and shows no table', async ({ page }) => {
  await mockApi(page, {
    ...ANSWERED, status: 'refused', answer: 'I can only read data.', sql: null, columns: [], rows: [], row_count: 0,
    stats: { ...ANSWERED.stats, sql_attempts: 0 },
  })
  await page.goto('/')
  await page.getByRole('button', { name: 'Delete all cancelled orders' }).click()
  await expect(page.getByText('Not allowed', { exact: true })).toBeVisible()
  await expect(page.getByText('The database itself blocks every change')).toBeVisible()
  await expect(page.getByText('without running a query')).toBeVisible()
  await expect(page.getByRole('table')).toHaveCount(0)
})

test('failed queries are only called fixed when there is an answer', async ({ page }) => {
  await mockApi(page, {
    ...ANSWERED, status: 'gave_up', answer: 'I could not write a working query.', sql: null, columns: [], rows: [],
    row_count: 0, stats: { ...ANSWERED.stats, sql_attempts: 3, failed_queries: 3 },
  })
  await page.goto('/')
  await askAbout(page, 'Rank routes by vibe')
  await expect(page.getByText('gpt-6-luna ran 3 queries in 3.2 s.')).toBeVisible()
  await expect(page.locator('.answer').getByText(/fix/i)).toHaveCount(0)
  await expect(page.getByRole('button', { name: 'Try again' })).toBeVisible()
})

test('no matching rows is said in words, not shown as an empty table', async ({ page }) => {
  await mockApi(page, { ...ANSWERED, answer: 'None.', rows: [], row_count: 0 })
  await page.goto('/')
  await askAbout(page, 'Deliveries to Mars')
  await expect(page.getByText('The query ran and found no matching rows.')).toBeVisible()
  await expect(page.getByRole('table')).toHaveCount(0)
})

test('a wide table says so and can be scrolled with the keyboard', async ({ page }) => {
  const columns = [...Array.from({ length: 12 }, (_, i) => `destination_city_${i}`), 'freight_cost_inr']
  await mockApi(page, { ...ANSWERED, columns, rows: [[...columns.slice(1).map(() => 'Thiruvananthapuram'), 123456.5]], row_count: 1 })
  await page.goto('/')
  await askAbout(page, 'Wide')
  const table = page.getByRole('region', { name: 'Result table: Wide' })
  await expect(page.getByText('Scroll the table sideways for more columns.')).toBeVisible()
  await table.focus()
  await page.keyboard.press('ArrowRight')
  await expect.poll(() => table.evaluate((el) => el.scrollLeft)).toBeGreaterThan(0)
  await expect(page.getByRole('cell', { name: '₹1,23,456.5' })).toBeAttached()
})

test('rate limit message from the server is shown with a retry button', async ({ page }) => {
  await mockApi(page, { status: 429, body: { detail: 'Please wait about 30 seconds and try again.' } })
  await page.goto('/')
  await askAbout(page, 'Anything')
  await expect(page.locator('.answer-text')).toHaveText('Please wait about 30 seconds and try again.')
  await expect(page.getByRole('button', { name: 'Try again' })).toBeVisible()
})

test('a sleeping server is explained, on load and while a question waits', async ({ page }) => {
  await page.route('**/api/**', () => {}) // never answers
  await page.goto('/')
  await expect(page.getByText('Waking the server')).toBeVisible()
  await askAbout(page, 'How many shipments?')
  await expect(page.locator('.pending')).toContainText('Waking the server')
})

test('a question can be cancelled, and comes back for editing', async ({ page }) => {
  await page.route('**/api/health', (route) => route.fulfill({ json: HEALTHY }))
  await page.route('**/api/ask', () => {})
  await page.goto('/')
  await askAbout(page, 'How many shipments?')
  await page.getByRole('button', { name: 'Cancel' }).click()
  await expect(page.getByLabel('Your question')).toHaveValue('How many shipments?')
  await expect(page.getByLabel('Your question')).toBeFocused()
  await expect(page.getByRole('heading', { name: 'How many shipments?' })).toHaveCount(0)
})

test('a banner warns when the server is unreachable', async ({ page }) => {
  await mockApi(page, ANSWERED, null)
  await page.goto('/')
  await expect(page.getByRole('alert')).toContainText("Can't reach the LogiQuery server")
})
