// ============================================================================
// Program.cs --- Match3 テスト用 Minimal API サーバー
// ============================================================================
// Match3Core の Board クラスを HTTP API として公開し、
// 静的 HTML ページからゲームロジックを呼び出せるようにする。
//
// 起動: dotnet run --project Match3Server
// テスト画面: http://localhost:5000
// ============================================================================

using Match3Core;

var builder = WebApplication.CreateBuilder(args);
var app = builder.Build();

// 静的ファイル配信（Match3TestPage/index.html）
app.UseDefaultFiles();
app.UseStaticFiles();

// ====================================================================
// ゲーム状態管理
// ====================================================================
// テスト用なのでインメモリでシンプルに管理する。
// 複数同時接続は想定しない。

Board? currentBoard = null;

// ====================================================================
// ヘルパー関数
// ====================================================================

// 盤面を2次元配列として返す
static int[][] GridToArray(Board board)
{
    var grid = new int[Board.Rows][];
    for (int r = 0; r < Board.Rows; r++)
    {
        grid[r] = new int[Board.Cols];
        for (int c = 0; c < Board.Cols; c++)
        {
            grid[r][c] = board.GetCell(r, c);
        }
    }
    return grid;
}

// ====================================================================
// API エンドポイント
// ====================================================================

// 新しいゲームを開始する
app.MapPost("/api/new-game", (NewGameRequest? req) =>
{
    int? seed = req?.Seed;
    int maxTurns = req?.MaxTurns ?? Board.DefaultMaxTurns;

    currentBoard = new Board(seed, maxTurns);

    return Results.Ok(new
    {
        grid = GridToArray(currentBoard),
        score = currentBoard.Score,
        turnCount = currentBoard.TurnCount,
        maxTurns = currentBoard.MaxTurns,
        gameOver = currentBoard.Result == GameResult.GameOver,
        legalMoves = currentBoard.GetLegalMoves()
            .Select(m => new { m.r1, m.c1, m.r2, m.c2 })
    });
});

// スワップを実行する
app.MapPost("/api/swap", (SwapRequest req) =>
{
    if (currentBoard == null)
    {
        return Results.BadRequest(new { error = "No active game. Call /api/new-game first." });
    }

    var result = currentBoard.ExecuteSwap(req.R1, req.C1, req.R2, req.C2);

    return Results.Ok(new
    {
        valid = result.IsValid,
        steps = result.Steps.Select(s => new
        {
            matches = s.Matches.Select(m => new
            {
                positions = m.Positions.Select(p => new { row = p.row, col = p.col }),
                piece = (int)m.Piece,
                length = m.Length
            }),
            removed = s.RemovedPositions.Select(p => new { row = p.row, col = p.col }),
            scoreGained = s.ScoreGained,
            chainCount = s.ChainCount,
            gridAfter = ConvertGrid(s.GridAfter)
        }),
        totalScore = result.TotalScore,
        chainCount = result.ChainCount,
        // 現在の盤面状態
        grid = GridToArray(currentBoard),
        score = currentBoard.Score,
        turnCount = currentBoard.TurnCount,
        maxTurns = currentBoard.MaxTurns,
        gameOver = currentBoard.Result == GameResult.GameOver,
        legalMoves = currentBoard.GetLegalMoves()
            .Select(m => new { m.r1, m.c1, m.r2, m.c2 })
    });
});

// 現在の盤面状態を取得する
app.MapGet("/api/state", () =>
{
    if (currentBoard == null)
    {
        return Results.BadRequest(new { error = "No active game. Call /api/new-game first." });
    }

    return Results.Ok(new
    {
        grid = GridToArray(currentBoard),
        score = currentBoard.Score,
        turnCount = currentBoard.TurnCount,
        maxTurns = currentBoard.MaxTurns,
        gameOver = currentBoard.Result == GameResult.GameOver,
        legalMoves = currentBoard.GetLegalMoves()
            .Select(m => new { m.r1, m.c1, m.r2, m.c2 })
    });
});

app.Run();

// ====================================================================
// ヘルパー: int[,] → int[][] 変換
// ====================================================================

static int[][] ConvertGrid(int[,] grid)
{
    int rows = grid.GetLength(0);
    int cols = grid.GetLength(1);
    var result = new int[rows][];
    for (int r = 0; r < rows; r++)
    {
        result[r] = new int[cols];
        for (int c = 0; c < cols; c++)
        {
            result[r][c] = grid[r, c];
        }
    }
    return result;
}

// ====================================================================
// リクエスト型
// ====================================================================

record NewGameRequest(int? Seed, int? MaxTurns);
record SwapRequest(int R1, int C1, int R2, int C2);
