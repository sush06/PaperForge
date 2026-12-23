import {test,expect} from '@playwright/test'
import {readFile} from 'node:fs/promises'

test.use({channel:'chrome', viewport:{width:1360,height:920}})
test('review, upload, export and compare', async({page,request}, info)=>{
  test.setTimeout(90000)
  const url='http://127.0.0.1:8064'
  await page.goto(url)
  await page.getByRole('button',{name:'Use offline OCR'}).click()
  const vendor=page.getByLabel('Vendor',{exact:true})
  await expect(vendor).toHaveValue('Fieldwork Studio',{timeout:30000})
  await page.screenshot({path:info.outputPath('desktop.png'),fullPage:true})
  const input=page.locator('input[accept*="application/pdf"]')
  const buffer=await (await request.get(url+'/api/sample')).body()
  await input.setInputFiles({name:'upload.png',mimeType:'image/png',buffer})
  await expect(page.getByText('upload.png')).toBeVisible()
  await expect(page.getByLabel('Total',{exact:true})).toHaveValue('3456.00',{timeout:30000})
  await vendor.fill('Revised vendor')
  for(const format of ['JSON','CSV']){
    const download=page.waitForEvent('download')
    await page.getByRole('button',{name:format}).click()
    expect(await readFile(await (await download).path(),'utf8')).toContain('Revised vendor')
  }
  await page.getByText('Benchmarks').click()
  await page.getByLabel('Model 1').selectOption('E3')
  await expect(page.locator('table')).toContainText('94.1%')
  await page.setViewportSize({width:390,height:844})
  await page.getByText('Workspace',{exact:true}).click()
  await expect(vendor).toHaveValue('Revised vendor')
  await page.screenshot({path:info.outputPath('phone.png'),fullPage:true})
  expect(await page.locator('body').boundingBox().then(b=>b!.width)).toBeLessThanOrEqual(390)
  await page.getByText('Reset edits').click()
  await expect(vendor).toHaveValue('Fieldwork Studio')
})
