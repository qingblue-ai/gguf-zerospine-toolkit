CC ?= gcc
CFLAGS ?= -O2 -fPIC -Wall -Wextra
LDFLAGS ?= -shared -ldl -lpthread

all: libgguf_ple_thp_preload.so

libgguf_ple_thp_preload.so: gguf_ple_thp_preload.c
	$(CC) $(CFLAGS) $< -o $@ $(LDFLAGS)

test: libgguf_ple_thp_preload.so
	python3 gguf_q8_spine_patcher.py --self-test

clean:
	rm -f libgguf_ple_thp_preload.so
