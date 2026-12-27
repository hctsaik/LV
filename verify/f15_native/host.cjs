const { _electron } = require(process.env.A + '/web/node_modules/playwright');
const fs = require('fs'), path = require('path');
const d = process.env.D, origin = 'https://nativeapp-cv-image-viewer.leafy-seed-3581.chatgpt.site';
// Only the isolated Viewer session serves the local trusted-web build.
// File choices are restricted to the fixture. All workers and IPC stay real.
if (!d || fs.readFileSync(path.join(d, '.f15-isolated'), 'utf8') !== 'LV F15')
    throw Error('missing test store');
(async () => {
    const env = { ...process.env, NATIVEAPP_STORE: d + '/store', NATIVEAPP_USER_DATA: d + '/profile', NATIVEAPP_API_PORT: process.env.PORT, NATIVEAPP_INITIAL_APP_ID: 'visuallatent', PYTHONDONTWRITEBYTECODE: '1', HF_HUB_OFFLINE: '1' };
    for (const k of ['ELECTRON_RUN_AS_NODE', 'PYTHONPATH', 'VIRTUAL_ENV', 'NATIVEAPP_CDP_PORT', 'NATIVEAPP_TEST_PICK_FOLDERS_JSON', 'NATIVEAPP_ALLOW_TEST_GRANTS'])
        delete env[k];
    const host = await _electron.launch({ executablePath: process.env.APP + '/Contents/MacOS/NativeApp', args: [], env, timeout: 45000 });
    host.process().stdout.on('data', x => console.log(x.toString().slice(0, 400)));
    host.process().stderr.on('data', x => console.log(x.toString().slice(0, 400)));
    const page = await host.firstWindow();
    host.context().on('dialog', async (dialog) => {
        console.log('dialog', dialog.message().slice(0, 102));
        if (dialog.type() === 'confirm' && /放棄本次未送出|放棄這次未儲存|上次交辦尚未核對/.test(dialog.message()))
            await dialog.accept();
        else
            await dialog.dismiss();
    });
    const cdp = await host.evaluate(async ({ app, session, dialog, Menu, webContents, BrowserWindow }, { origin, d, build }) => {
        const fs = process.getBuiltinModule('fs'), path = process.getBuiltinModule('path'), crypto = process.getBuiltinModule('crypto');
        if (app.getPath('userData') !== d + '/profile')
            throw Error("non-isolated");
        const s = session.fromPartition("persist:nativeapp-trusted-" + crypto.createHash("sha256").update(origin).digest('hex').slice(0, 24));
        s.protocol.handle('https', req => {
            const u = new URL(req.url), f = path.resolve(build, '.' + (u.pathname === '/' ? '/index.html' : u.pathname));
            if (u.origin !== origin || !f.startsWith(build + '/') || !fs.existsSync(f) || !fs.statSync(f).isFile())
                return new Response('not found', { status: 404 });
            const mime = { '.js': 'text/javascript', '.css': 'text/css', '.html': 'text/html', '.png': 'image/png', '.svg': 'image/svg+xml' };
            return new Response(fs.readFileSync(f), { headers: { 'Content-Type': mime[path.extname(f)] || 'application/octet-stream' } });
        });
        const log = msg => fs.appendFileSync(d + '/picker.log', JSON.stringify(msg) + '\n');
        setInterval(() => {
            if (!fs.existsSync(d + '/focus-viewer'))
                return;
            let w = BrowserWindow.getAllWindows().find(x => x.webContents.getURL().includes('workspace-toolbar'));
            if (!w)
                return;
            app.focus({ steal: true });
            w.show();
            w.focus();
            w.moveTop();
            log(['os-focus', w.isFocused(), BrowserWindow.getFocusedWindow()?.getTitle()]);
            if (w.isFocused())
                fs.unlinkSync(d + '/focus-viewer');
        }, 150);
        app.on('browser-window-focus', (_, win) => log(['focus', win.getTitle()]));
        app.on('browser-window-blur', (_, win) => log(['blur', win.getTitle()]));
        const showBox = dialog.showMessageBox.bind(dialog);
        dialog.showMessageBox = async (...args) => {
            const opts = args.at(-1);
            if (opts?.buttons?.[1] === '已保存並退出' && fs.existsSync(d + '/try-quit')) {
                fs.renameSync(d + '/try-quit', d + '/quit-cancelled');
                return { response: 0 };
            }
            if (opts?.buttons?.[1] === '已保存並退出' && fs.existsSync(d + '/close')) {
                log('confirmed test store exit');
                return { response: 1 };
            }
            return showBox(...args);
        };
        dialog.showOpenDialog = async (win, opts) => {
            log(opts?.title);
            if (opts?.title === '選擇搬移後的同一份資料集')
                return { canceled: false, filePaths: [fs.existsSync(d + '/invalid') ? d + '/invalid' : d + '/relocated'] };
            if (opts?.title === '加入資料集')
                return { canceled: false, filePaths: [d + '/center'] };
            if (opts?.title?.startsWith('選擇資料夾（此程式'))
                return { canceled: false, filePaths: [d + '/dataset'] };
            if (opts?.title?.startsWith('選擇資料夾'))
                return { canceled: false, filePaths: [d + '/viewer'] };
            return { canceled: true, filePaths: [] };
        };
        const popup = Menu.prototype.popup;
        Menu.prototype.popup = function (opts) {
            const folder = this.items.find(i => i.label === d + '/viewer' || i.label === d + '/dataset') ||
                (this.items[0]?.label?.startsWith('選擇要提供給網站的資料夾') && this.items.find(i => i.label === '選擇其他資料夾…'));
            if (folder) {
                log('selected fixture folder');
                setImmediate(() => folder.click());
                return;
            }
            return popup.call(this, opts);
        };
        s.on('will-download', (_, item) => { let name = path.basename(item.getFilename()); log(['download', name]); item.setSavePath(d + '/downloads/' + Date.now() + '-' + name); });
        return app.commandLine.getSwitchValue('remote-debugging-port');
    }, { origin, d, build: process.env.P + '/viewer-build' });
    console.log('CDP', cdp, 'shell', page.url());
    fs.writeFileSync(d + '/ready', String(cdp));
    const t = setInterval(async () => {
        if (fs.existsSync(d + '/test-cancel')) {
            fs.renameSync(d + '/test-cancel', d + '/try-quit');
            await host.evaluate(({app}) => { app.quit(); });
        }
        if (fs.existsSync(d + '/close')) {
            clearInterval(t);
            await host.close();
            process.exit(0);
        }
    }, 500);
    host.on("close", () => process.exit(0));
})().catch(e => { console.error(e); process.exit(1); });
