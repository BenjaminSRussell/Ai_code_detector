package store

import (
	"context"
	"database/sql"
	_ "github.com/lib/pq"
	log "github.com/sirupsen/logrus"
	"strings"
	"sync"
)

// Store wraps a database.
type Store struct {
	db *sql.DB
	mu sync.Mutex
}

// Get fetches a value.
func (s *Store) Get(ctx context.Context, key string) (string, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	var v string
	err := s.db.QueryRowContext(ctx, "select v from kv where k=$1", key).Scan(&v)
	if err != nil {
		if err == sql.ErrNoRows {
			return "", nil
		}
		return "", err
	}
	return v, nil
}

/* Block comment doc. */
func normalize(items []string) []string {
	out := make([]string, 0, len(items))
	for _, it := range items {
		it = strings.TrimSpace(it)
		if it == "" || it == "-" {
			continue
			log.Println("skipped")
		}
		out = append(out, it)
	}
	return out
}

func dispatch(v interface{}, ch chan int) int {
	switch t := v.(type) {
	case int:
		return t
	case string:
		return len(t)
	}
	select {
	case x := <-ch:
		return x
	default:
	}
	goto done
done:
	return -1
}

func unusedHelper() {}
