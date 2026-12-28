using System;
using System.Drawing;
using System.Drawing.Drawing2D;
using System.IO;
using System.Runtime.InteropServices;
using System.Windows.Forms;

sealed class RedDot : Form {
    [DllImport("user32.dll")] static extern bool SetProcessDpiAwarenessContext(IntPtr context);
    static readonly string prefs = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "RedDot5mm", "width.txt");
    readonly Timer idle = new Timer { Interval=750 };
    PointF point;
    bool hidden, follow, dragging, calibrating;
    int ruler, saved;
    float Diameter { get { return ruler / 20f; } }

    RedDot() {
        Text="赤点 5mm";
        StartPosition=FormStartPosition.Manual;
        FormBorderStyle=FormBorderStyle.None;
        Bounds=Screen.PrimaryScreen.Bounds;
        BackColor=Color.White;
        DoubleBuffered=true;
        AutoScaleMode=AutoScaleMode.None;
        ruler=(int)Math.Round(Width*100.0/294);
        try {
            int value;
            if (int.TryParse(File.ReadAllText(prefs),out value) && value>100 && value<Width-60) ruler=value;
        } catch(IOException) {} catch(UnauthorizedAccessException) {}
        CenterDot();
        idle.Tick+=delegate { HidePointer(); };
        Shown+=delegate { Activate(); HidePointer(); };
        Deactivate+=delegate { dragging=follow=false; ShowPointer(); };
        Activated+=delegate { HidePointer(); };
        FormClosed+=delegate { ShowPointer(); idle.Dispose(); };
    }
    void HidePointer() { idle.Stop(); if (!hidden) { Cursor.Hide(); hidden=true; } }
    void ShowPointer() { idle.Stop(); if (hidden) { Cursor.Show(); hidden=false; } }
    void CenterDot() { Place(ClientSize.Width/2f,ClientSize.Height/2f); }
    void Place(float x,float y) {
        float r=Diameter/2+0.5f;
        point=new PointF(Math.Max(r,Math.Min(ClientSize.Width-r,x)),Math.Max(r,Math.Min(ClientSize.Height-r,y)));
        Invalidate();
    }
    protected override void OnMouseDown(MouseEventArgs e) {
        if (calibrating) return;
        if (e.Button==MouseButtons.Right) follow=!follow;
        if (e.Button==MouseButtons.Left) { follow=false; dragging=true; }
        if (e.Button==MouseButtons.Left || e.Button==MouseButtons.Right) { Place(e.X,e.Y); HidePointer(); }
    }
    protected override void OnMouseUp(MouseEventArgs e) { if (e.Button==MouseButtons.Left) dragging=false; }
    protected override void OnMouseMove(MouseEventArgs e) {
        if (calibrating || ActiveForm!=this) return;
        if (follow || dragging) { HidePointer(); Place(e.X,e.Y); }
        else { ShowPointer(); idle.Start(); }
    }
    protected override void OnKeyDown(KeyEventArgs e) {
        if (calibrating) {
            if (e.KeyCode==Keys.Left) ruler=Math.Max(101,ruler-1);
            if (e.KeyCode==Keys.Right) ruler=Math.Min(Width-61,ruler+1);
            if (e.KeyCode==Keys.Escape) { ruler=saved; calibrating=false; }
            if (e.KeyCode==Keys.Enter) {
                try {
                    Directory.CreateDirectory(Path.GetDirectoryName(prefs));
                    File.WriteAllText(prefs,ruler.ToString());
                    calibrating=false;
                } catch(Exception ex) { MessageBox.Show(ex.Message); }
            }
            Place(point.X,point.Y);
            return;
        }
        if (e.KeyCode==Keys.Escape) { Close(); return; }
        if (e.KeyCode==Keys.C) { saved=ruler; calibrating=true; follow=dragging=false; Invalidate(); }
        if (e.KeyCode==Keys.Space) { follow=dragging=false; CenterDot(); }
        int step=e.Shift?10:1;
        if (e.KeyCode==Keys.Left) Place(point.X-step,point.Y);
        if (e.KeyCode==Keys.Right) Place(point.X+step,point.Y);
        if (e.KeyCode==Keys.Up) Place(point.X,point.Y-step);
        if (e.KeyCode==Keys.Down) Place(point.X,point.Y+step);
        HidePointer();
    }
    protected override void OnPaint(PaintEventArgs e) {
        Graphics g=e.Graphics;
        if (calibrating) {
            int x=(Width-ruler)/2,y=Height/2;
            g.DrawLine(Pens.Black,x,y,x+ruler,y);
            foreach(int a in new int[]{x,x+ruler}) g.DrawLine(Pens.Black,a,y-18,a,y+18);
            using (Font font=new Font("Yu Gothic UI",15))
            using (StringFormat fmt=new StringFormat { Alignment=StringAlignment.Center })
                g.DrawString("左右の目盛りの間が実測 100 mm になるように ← → で調整\nEnter で保存　　Esc で取り消し",font,Brushes.Black,Width/2,y+45,fmt);
            return;
        }
        g.SmoothingMode=SmoothingMode.AntiAlias;
        float d=Diameter;
        g.FillEllipse(Brushes.Red,point.X-d/2,point.Y-d/2,d,d);
    }
    [STAThread] static int Main(string[] args) {
        SetProcessDpiAwarenessContext(new IntPtr(-4));
        Application.EnableVisualStyles();
        using (var app=new RedDot()) {
            if (args.Length==1 && args[0]=="--test") {
                using (var b=new Bitmap(app.Width,app.Height)) {
                    app.DrawToBitmap(b,app.ClientRectangle);
                    int pixels=0;
                    for(int i=0;i<b.Width;i++) if(b.GetPixel(i,b.Height/2).G<128) pixels++;
                    if(Math.Abs(pixels-app.Diameter)>1 || b.GetPixel(0,0).ToArgb()!=Color.White.ToArgb()) return 1;
                    app.OnMouseDown(new MouseEventArgs(MouseButtons.Left,1,200,300,0));
                    app.DrawToBitmap(b,app.ClientRectangle);
                    if(b.GetPixel(200,300).ToArgb()!=Color.Red.ToArgb() || b.GetPixel(b.Width/2,b.Height/2).G!=255) return 2;
                    app.OnKeyDown(new KeyEventArgs(Keys.Space));
                    if(app.point!=new PointF(b.Width/2f,b.Height/2f)) return 3;
                    app.ShowPointer();
                    return 0;
                }
            }
            Application.Run(app);
        }
        return 0;
    }
}
