import {test,expect} from '@playwright/test'
import {createHash} from 'node:crypto'
import {readFile} from 'node:fs/promises'

test.use({channel:'chrome'})
test('saved comparison and document-bound import',async({page,request})=>{
 test.setTimeout(90000)
 const url='http://127.0.0.1:8064'
 await page.goto(url)
 await page.getByText('Covered ID',{exact:true}).click()
 await expect(page.getByText('Saved E4',{exact:true})).toBeVisible({timeout:30000})
 await page.getByText('Use all E4 fields').click()
 await expect(page.getByLabel('Invoice number',{exact:true})).toHaveValue('')
 await expect(page.getByLabel('Vendor',{exact:true})).toHaveValue('Elm Studio')
 const data=await (await request.get(url+'/api/sample')).body()
 await page.locator('input[accept*="application/pdf"]').setInputFiles({name:'sample.png',mimeType:'image/png',buffer:data})
 await page.getByRole('button',{name:'Use offline OCR'}).click()
 await page.getByText('Run E4 in Colab').click({timeout:30000})
 const download=page.waitForEvent('download')
 await page.getByText('Export PNG').click()
 const png=await readFile(await (await download).path())
 const revision=(await (await request.get(url+'/api/status')).json()).revision
 const upload=(digest:string)=>page.getByLabel('E4 result file').setInputFiles({name:'result.json',mimeType:'application/json',buffer:Buffer.from(JSON.stringify({engine:'e4',digest,revision,fields:{vendor:'Test prediction'}}))})
 await upload('wrong')
 await expect(page.getByRole('alert')).toBeVisible()
 await upload(createHash('sha256').update(png).digest('hex'))
 await page.getByLabel('Use E4 Vendor').click()
 await expect(page.getByLabel('Vendor',{exact:true})).toHaveValue('Test prediction')
})
