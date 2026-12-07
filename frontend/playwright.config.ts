import { defineConfig, devices } from '@playwright/test'

// The tests fake the API in the browser (page.route), so no back end, database or API key is needed.
export default defineConfig({
  testDir: './e2e',
  fullyParallel: true,
  forbidOnly: !!process.env.CI,
  retries: process.env.CI ? 1 : 0,
  reporter: process.env.CI ? 'github' : 'list',
  use: {
    baseURL: 'http://localhost:5174',
    trace: 'on-first-retry',
  },
  projects: [{ name: 'chromium', use: { ...devices['Desktop Chrome'] } }],
  webServer: {
    // A separate port, and --bypass-lock so tests can run while you have `npm run dev` open on 5173.
    command: 'npm run dev -- --port 5174 --strictPort --bypass-lock',
    url: 'http://localhost:5174',
    reuseExistingServer: !process.env.CI,
  },
})
