//! A small line editor for the raw-mode REPL: the linenoise ANSI subset in house
//! style, no terminfo and no dependency. It reads bytes from a std.Io.Reader and
//! writes ANSI to a std.Io.Writer, so it carries no termios and compiles on every
//! target; the caller (repl.zig) puts the terminal in raw mode before driving it.
//! The edit buffer and the history ring are both bounded and asserted.

const std = @import("std");
const assert = std.debug.assert;

pub const line_max = 4096;
const history_max = 256;
// A CSI sequence we recognize is at most ESC [ 3 ~ (4 bytes); cap the parse well
// above that so a malformed sequence cannot spin.
const escape_max = 8;

// The control bytes the editor acts on, named so the dispatch reads as itself.
const key = struct {
    const ctrl_a = 1;
    const ctrl_c = 3;
    const ctrl_d = 4;
    const ctrl_e = 5;
    const ctrl_h = 8;
    const tab = 9;
    const ctrl_k = 11;
    const ctrl_l = 12;
    const cr = '\r';
    const lf = '\n';
    const esc = 27;
    const del = 127;
};

pub const Editor = struct {
    in: *std.Io.Reader,
    out: *std.Io.Writer,
    gpa: std.mem.Allocator,

    buf: [line_max]u8 = undefined,
    len: usize = 0,
    pos: usize = 0,

    history: [history_max][]u8 = undefined,
    hist_count: usize = 0,

    // Set by the host: the banner reprinted on Ctrl-L, and the word lists Tab
    // completes against (keywords, or dot-commands when the word starts with '.').
    header: []const u8 = "",
    keywords: []const []const u8 = &.{},
    dot_commands: []const []const u8 = &.{},

    pub fn init(in: *std.Io.Reader, out: *std.Io.Writer, gpa: std.mem.Allocator) Editor {
        return .{ .in = in, .out = out, .gpa = gpa };
    }

    pub fn deinit(self: *Editor) void {
        for (self.history[0..self.hist_count]) |line| self.gpa.free(line);
        self.hist_count = 0;
    }

    /// Reads and edits one line, returning it (a slice into the editor's buffer,
    /// valid until the next read_line) or null on EOF / Ctrl-D on an empty line.
    pub fn read_line(self: *Editor, prompt: []const u8) ?[]const u8 {
        self.len = 0;
        self.pos = 0;
        // hist_view walks back from hist_count; == hist_count means "current line".
        var hist_view = self.hist_count;
        self.refresh(prompt);

        while (true) {
            const b = self.in.takeByte() catch return null; // read error / EOF
            switch (b) {
                key.cr, key.lf => {
                    self.write("\r\n");
                    self.flush();
                    self.remember();
                    return self.buf[0..self.len];
                },
                key.del, key.ctrl_h => self.backspace(prompt),
                key.ctrl_c => { // abandon the line, fresh prompt
                    self.len = 0;
                    self.pos = 0;
                    self.write("\r\n");
                    self.refresh(prompt);
                },
                key.ctrl_d => { // EOF on an empty line, else delete forward
                    if (self.len == 0) return null;
                    self.delete_forward(prompt);
                },
                key.ctrl_a => self.move_home(prompt),
                key.ctrl_e => self.move_end(prompt),
                key.ctrl_k => self.kill_to_end(prompt),
                key.ctrl_l => self.clear_screen(prompt),
                key.tab => self.complete(prompt),
                key.esc => self.escape(prompt, &hist_view),
                else => if (b >= 32 and b < 127) self.insert(prompt, b),
            }
        }
    }

    fn insert(self: *Editor, prompt: []const u8, b: u8) void {
        assert(self.pos <= self.len);
        if (self.len >= line_max) return; // full line: ignore extra input
        assert(self.len < line_max);
        var i = self.len;
        while (i > self.pos) : (i -= 1) self.buf[i] = self.buf[i - 1];
        self.buf[self.pos] = b;
        self.len += 1;
        self.pos += 1;
        self.refresh(prompt);
    }

    fn backspace(self: *Editor, prompt: []const u8) void {
        assert(self.pos <= self.len);
        assert(self.len <= line_max);
        if (self.pos == 0) return;
        var i = self.pos - 1;
        while (i < self.len - 1) : (i += 1) self.buf[i] = self.buf[i + 1];
        self.len -= 1;
        self.pos -= 1;
        self.refresh(prompt);
    }

    fn delete_forward(self: *Editor, prompt: []const u8) void {
        assert(self.pos <= self.len);
        assert(self.len <= line_max);
        if (self.pos >= self.len) return;
        var i = self.pos;
        while (i < self.len - 1) : (i += 1) self.buf[i] = self.buf[i + 1];
        self.len -= 1;
        self.refresh(prompt);
    }

    fn kill_to_end(self: *Editor, prompt: []const u8) void {
        assert(self.pos <= self.len);
        assert(self.len <= line_max);
        self.len = self.pos;
        self.refresh(prompt);
    }

    fn move_home(self: *Editor, prompt: []const u8) void {
        assert(self.pos <= self.len);
        self.pos = 0;
        self.refresh(prompt);
    }

    fn move_end(self: *Editor, prompt: []const u8) void {
        assert(self.pos <= self.len);
        self.pos = self.len;
        self.refresh(prompt);
    }

    // Ctrl-L: clear the screen, reprint the banner, redraw the current line.
    fn clear_screen(self: *Editor, prompt: []const u8) void {
        self.write("\x1b[2J\x1b[H"); // erase display, cursor home
        self.write(self.header);
        self.refresh(prompt);
    }

    // Tab: complete the word before the cursor against the keyword list (or the
    // dot-command list when it starts with '.'), advancing to the longest common
    // prefix of the matches. Allocates nothing.
    fn complete(self: *Editor, prompt: []const u8) void {
        var start = self.pos;
        while (start > 0 and is_word_byte(self.buf[start - 1])) start -= 1;
        const word = self.buf[start..self.pos];
        if (word.len == 0) return;
        const list = if (word[0] == '.') self.dot_commands else self.keywords;
        var lcp: ?[]const u8 = null;
        for (list) |cand| {
            if (!std.mem.startsWith(u8, cand, word)) continue;
            lcp = if (lcp) |p| common_prefix(p, cand) else cand;
        }
        const target = lcp orelse return;
        assert(target.len >= word.len);
        var i = word.len;
        while (i < target.len) : (i += 1) self.insert(prompt, target[i]);
    }

    // Parses a CSI escape sequence, bounded so a malformed one cannot spin.
    fn escape(self: *Editor, prompt: []const u8, hist_view: *usize) void {
        const b1 = self.in.takeByte() catch return;
        if (b1 != '[' and b1 != 'O') return; // not a CSI/SS3 we handle
        var seq: [escape_max]u8 = undefined;
        var n: usize = 0;
        while (n < escape_max) {
            const c = self.in.takeByte() catch return;
            seq[n] = c;
            n += 1;
            // A final byte ends a CSI sequence: a letter or '~'.
            if ((c >= 'A' and c <= 'Z') or c == '~') break;
        }
        assert(n > 0);
        assert(n <= escape_max);
        const final = seq[n - 1];
        switch (final) {
            'A' => self.history_prev(prompt, hist_view),
            'B' => self.history_next(prompt, hist_view),
            'C' => if (self.pos < self.len) {
                self.pos += 1;
                self.refresh(prompt);
            },
            'D' => if (self.pos > 0) {
                self.pos -= 1;
                self.refresh(prompt);
            },
            'H' => self.move_home(prompt),
            'F' => self.move_end(prompt),
            '~' => if (n >= 2 and seq[0] == '3') self.delete_forward(prompt), // Del
            else => {},
        }
    }

    fn history_prev(self: *Editor, prompt: []const u8, hist_view: *usize) void {
        if (hist_view.* == 0) return;
        hist_view.* -= 1;
        self.load_history(prompt, hist_view.*);
    }

    fn history_next(self: *Editor, prompt: []const u8, hist_view: *usize) void {
        assert(hist_view.* <= self.hist_count);
        if (hist_view.* >= self.hist_count) return;
        hist_view.* += 1;
        if (hist_view.* == self.hist_count) {
            self.len = 0;
            self.pos = 0;
            self.refresh(prompt);
        } else {
            self.load_history(prompt, hist_view.*);
        }
    }

    fn load_history(self: *Editor, prompt: []const u8, index: usize) void {
        assert(index < self.hist_count);
        const line = self.history[index];
        const n = @min(line.len, line_max);
        assert(n <= line_max);
        @memcpy(self.buf[0..n], line[0..n]);
        self.len = n;
        self.pos = n;
        self.refresh(prompt);
    }

    // Appends the finished line to the history ring, evicting the oldest at the cap.
    fn remember(self: *Editor) void {
        if (self.len == 0) return;
        const copy = self.gpa.dupe(u8, self.buf[0..self.len]) catch return;
        if (self.hist_count < history_max) {
            self.history[self.hist_count] = copy;
            self.hist_count += 1;
        } else {
            self.gpa.free(self.history[0]);
            var i: usize = 0;
            while (i < history_max - 1) : (i += 1) self.history[i] = self.history[i + 1];
            self.history[history_max - 1] = copy;
        }
        assert(self.hist_count <= history_max);
    }

    // Positions the cursor at pos after redrawing the prompt and buffer on one line.
    fn refresh(self: *Editor, prompt: []const u8) void {
        assert(self.pos <= self.len);
        assert(self.len <= line_max);
        self.write("\r"); // column 0
        self.write(prompt);
        self.write(self.buf[0..self.len]);
        self.write("\x1b[K"); // erase to end of line
        // Move the cursor back to `pos`: go to column 0, then forward.
        self.write("\r");
        self.forward(prompt.len + self.pos);
        self.flush();
    }

    fn forward(self: *Editor, cols: usize) void {
        if (cols == 0) return;
        var b: [16]u8 = undefined;
        const s = std.fmt.bufPrint(&b, "\x1b[{d}C", .{cols}) catch return;
        self.write(s);
    }

    fn write(self: *Editor, bytes: []const u8) void {
        self.out.writeAll(bytes) catch {};
    }

    fn flush(self: *Editor) void {
        self.out.flush() catch {};
    }
};

// A byte that belongs to a completable token: an identifier char, or '.' so a
// dot-command (".help") completes as one word.
fn is_word_byte(b: u8) bool {
    return (b >= 'a' and b <= 'z') or (b >= 'A' and b <= 'Z') or
        (b >= '0' and b <= '9') or b == '_' or b == '.';
}

fn common_prefix(a: []const u8, b: []const u8) []const u8 {
    const n = @min(a.len, b.len);
    var i: usize = 0;
    while (i < n and a[i] == b[i]) : (i += 1) {}
    return a[0..i];
}

test "type a line and submit" {
    var in = std.Io.Reader.fixed("hello\r");
    var obuf: [1024]u8 = undefined;
    var out = std.Io.Writer.fixed(&obuf);
    var ed = Editor.init(&in, &out, std.testing.allocator);
    defer ed.deinit();
    try std.testing.expectEqualStrings("hello", ed.read_line("> ").?);
}

test "backspace deletes the char before the cursor" {
    var in = std.Io.Reader.fixed("abcX\x7f\r"); // type abcX, backspace, enter
    var obuf: [1024]u8 = undefined;
    var out = std.Io.Writer.fixed(&obuf);
    var ed = Editor.init(&in, &out, std.testing.allocator);
    defer ed.deinit();
    try std.testing.expectEqualStrings("abc", ed.read_line("> ").?);
}

test "left arrow then insert goes mid-line" {
    var in = std.Io.Reader.fixed("ac\x1b[Db\r"); // type ac, left, insert b -> abc
    var obuf: [1024]u8 = undefined;
    var out = std.Io.Writer.fixed(&obuf);
    var ed = Editor.init(&in, &out, std.testing.allocator);
    defer ed.deinit();
    try std.testing.expectEqualStrings("abc", ed.read_line("> ").?);
}

test "ctrl-d on an empty line is EOF" {
    var in = std.Io.Reader.fixed("\x04");
    var obuf: [1024]u8 = undefined;
    var out = std.Io.Writer.fixed(&obuf);
    var ed = Editor.init(&in, &out, std.testing.allocator);
    defer ed.deinit();
    try std.testing.expect(ed.read_line("> ") == null);
}

test "up arrow recalls the previous line" {
    var in = std.Io.Reader.fixed("first\r\x1b[A\r"); // submit "first", then up + enter
    var obuf: [4096]u8 = undefined;
    var out = std.Io.Writer.fixed(&obuf);
    var ed = Editor.init(&in, &out, std.testing.allocator);
    defer ed.deinit();
    try std.testing.expectEqualStrings("first", ed.read_line("> ").?);
    try std.testing.expectEqualStrings("first", ed.read_line("> ").?);
}

test "tab completes a unique keyword" {
    var in = std.Io.Reader.fixed("functio\t\r"); // "functio" + Tab -> "function"
    var obuf: [1024]u8 = undefined;
    var out = std.Io.Writer.fixed(&obuf);
    var ed = Editor.init(&in, &out, std.testing.allocator);
    ed.keywords = &.{ "function", "for", "while" };
    defer ed.deinit();
    try std.testing.expectEqualStrings("function", ed.read_line("> ").?);
}

test "tab completes a dot-command" {
    var in = std.Io.Reader.fixed(".he\t\r"); // ".he" + Tab -> ".help"
    var obuf: [1024]u8 = undefined;
    var out = std.Io.Writer.fixed(&obuf);
    var ed = Editor.init(&in, &out, std.testing.allocator);
    ed.dot_commands = &.{ ".help", ".clear", ".exit", ".load" };
    defer ed.deinit();
    try std.testing.expectEqualStrings(".help", ed.read_line("> ").?);
}

test "tab advances only to the common prefix when several match" {
    var in = std.Io.Reader.fixed("fo\t\r"); // "fo" + Tab -> "foo" (prefix of foo/food)
    var obuf: [1024]u8 = undefined;
    var out = std.Io.Writer.fixed(&obuf);
    var ed = Editor.init(&in, &out, std.testing.allocator);
    ed.keywords = &.{ "foo", "food" };
    defer ed.deinit();
    try std.testing.expectEqualStrings("foo", ed.read_line("> ").?);
}
