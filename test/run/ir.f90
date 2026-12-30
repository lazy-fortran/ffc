!> The intermediate representation: every operation with every type, with values computed here, random expressions, and the programs in
!> test/ir. The compiler from the chain and the one from gfortran write the same, and a program does the same as machine code for x86-64
!> and ARM64 (in qemu-aarch64) and as WebAssembly module, which Node runs. SEED in the environment chooses the random values.
program test_ir
  use, intrinsic :: iso_fortran_env, only: int32, int64, real32, real64
  use test_tools
  implicit none
  integer, parameter :: long = selected_int_kind(38)   ! holds all values of 64 bits with and without sign
  character(len=3), parameter :: kinds(10) = ['i8 ', 'i16', 'i32', 'i64', 'u8 ', 'u16', 'u32', 'u64', 'f32', 'f64']
  integer, parameter :: bits(10) = [8, 16, 32, 64, 8, 16, 32, 64, 32, 64], i32 = 3, u64 = 8, f32 = 9
  type :: number                                     ! n for the integer kinds, x for the real ones
    integer :: kind = i32
    integer(long) :: n = 0
    real(real64) :: x = 0
  end type number
  character(len=80), allocatable :: labels(:)
  character(len=:), allocatable :: names, name
  integer :: seed, code, data, checks, tables
  logical :: has_arm64
  call begin('ir')
  call build_hosts('ir_to_a2 ir_to_module')
  call choose_seed()
  has_arm64 = status_of('command -v qemu-aarch64 > /dev/null') == 0
  if (has_arm64) then
    call step('chain for ARM64', 'sh $fortseed/bootstrap.sh aarch64')
  else
    if (status_of('test $processor = aarch64') /= 0) print '(a)', 'ARM64: only translated, NOT run, needs qemu-aarch64'
  end if
  call write_operations()
  call check_values('operations')
  call write_expressions()
  call check_values('expressions')
  call step('list of the programs', 'ls test/ir/*.ir > $work/names')
  names = content(work//'/names')
  do while (len(names) > 0)
    name = first_line(names)
    if (execute(name) /= 0) call fail(name//': status not 0')
    if (first_difference(work//'/got', name(:len(name) - 2)//'out') /= '') &
      call fail(name//': '//first_difference(work//'/got', name(:len(name) - 2)//'out'))
    print '(a)', name//': output as expected'
  end do

contains

  subroutine choose_seed()
    character(len=20) :: argument
    integer :: size
    real :: chance
    call get_environment_variable('SEED', argument)
    if (argument == '') then
      call random_number(chance)
      seed = int(chance*1e6)
    else
      read (argument, *) seed
    end if
    call random_seed(size=size)
    call random_seed(put=spread(seed, 1, size))
  end subroutine choose_seed

  !> Runs as machine code and as module, with the same status and output
  function execute(path) result(status)
    character(len=*), intent(in) :: path
    integer :: status, status_of_module
    call step(path, '{ test $processor = x86_64 || echo target $processor; cat '//path//'; } > $work/in.ir')
    call translate(work//'/in.ir', 'ir_to_a2', '$work/ours.a2')
    call step(path//' in a2', 'cat src/program_start.a2 $work/ours.a2 | $run $chain/a2 > $work/program')
    call translate(path, 'ir_to_module', '$work/program.wasm')
    status = status_of('timeout 20 $run $work/program < /dev/null > $work/got 2> $work/got.messages')
    status_of_module = status_of('timeout 60 node webassembly/run.js $work/program.wasm < /dev/null '// &
                                 '> $work/got.module 2> $work/module.messages')
    if (first_difference(work//'/got.module', work//'/got') /= '') &
      call fail(path//', SEED='//number_text(seed)//', as module: '//first_difference(work//'/got.module', work//'/got')// &
                newline//content(work//'/module.messages'))
    if (status /= status_of_module .or. first_difference(work//'/module.messages', work//'/got.messages') /= '') &
      call fail(path//', SEED='//number_text(seed)//', as module: status '//number_text(status_of_module)//' instead of '// &
                number_text(status)//newline//content(work//'/module.messages'))
    call compare_with_arm64(path, status)
  end function execute

  !> The same program for ARM64, in qemu-user, has the same status and output. Without qemu-aarch64 it is only translated
  subroutine compare_with_arm64(path, status)
    character(len=*), intent(in) :: path
    integer, intent(in) :: status
    integer :: status_on_arm64
    call step(path//' for ARM64', '{ echo target aarch64; cat '//path//'; } > $work/arm64.ir')
    call translate(work//'/arm64.ir', 'ir_to_a2', '$work/arm64.a2')
    if (.not. has_arm64) return
    call step(path//' in a2 for ARM64', 'cat src/program_start.a2 $work/arm64.a2 | '// &
              '$(cat $fortseed/build/aarch64/run) $fortseed/build/aarch64/a2 > $work/program.arm64')
    status_on_arm64 = status_of('timeout 60 $(cat $fortseed/build/aarch64/run) $work/program.arm64 < /dev/null '// &
                                '> $work/got.arm64 2> $work/arm64.messages')
    if (status_on_arm64 /= status .or. first_difference(work//'/got.arm64', work//'/got') /= '') &
      call fail(path//', SEED='//number_text(seed)//', on ARM64: status '//number_text(status_on_arm64)//' instead of '// &
                number_text(status)//', '//first_difference(work//'/got.arm64', work//'/got'))
  end subroutine compare_with_arm64

  subroutine translate(path, translator, output)
    character(len=*), intent(in) :: path, translator, output
    call step(path, '$run $build/'//translator//' < '//path//' > '//output)
    call step(path//' by the compiler of gfortran', '$build/host-'//translator//' < '//path//' > $work/host')
    call step(path//': '//translator//' of the chain and of gfortran write different texts', 'cmp '//output//' $work/host')
  end subroutine translate

  !> The program prints the numbers of the wrong results
  subroutine check_values(name)
    character(len=*), intent(in) :: name
    character(len=:), allocatable :: output, line, wrong
    integer :: status, which
    call lines(code, 'end_procedure')
    close (code)
    close (data)
    call step(name, 'cat $work/data $work/code > $work/'//name//'.ir')
    status = execute(work//'/'//name//'.ir')
    output = content(work//'/got')
    if (status /= 0 .or. len(output) > 0) then
      wrong = ''
      do while (len(output) > 0)
        line = first_line(output)
        read (line, *) which
        wrong = wrong//newline//trim(labels(which))
      end do
      call fail(name//', SEED='//number_text(seed)//', status '//number_text(status)//', wrong:'//wrong)
    end if
    print '(a,i0,a,i0)', name//': ', checks, ' correct results, seed ', seed
  end subroutine check_values

  subroutine start_program()
    checks = 0
    tables = 0
    if (allocated(labels)) deallocate (labels)
    allocate (labels(10000))
    open (newunit=code, file=work//'/code', status='replace', action='write')
    open (newunit=data, file=work//'/data', status='replace', action='write')
    call lines(data, 'procedure failed 0|parameter 0|load i32|call print_number 1|constant i32 10|call write_byte 1|end_procedure')
    call lines(data, 'procedure print_number 0|parameter 0|load i64|constant i64 9|greater i64|if|'// &
               'parameter 0|load i64|constant i64 10|divide i64|call print_number 1|end|'// &
               'parameter 0|load i64|constant i64 10|remainder i64|constant i32 48|add i32|'// &
               'call write_byte 1|end_procedure')
    call lines(code, 'procedure start 1016')
  end subroutine start_program

  subroutine lines(unit, text)                       ! | separates them
    integer, intent(in) :: unit
    character(len=*), intent(in) :: text
    integer :: i, first
    first = 1
    do i = 1, len(text) + 1
      if (i <= len(text)) then
        if (text(i:i) /= '|') cycle
      end if
      write (unit, '(a)') text(first:i - 1)
      first = i + 1
    end do
  end subroutine lines

  !> A value on the stack: a constant, from data that begin at an odd address, or from a local variable
  subroutine put(value)
    type(number), intent(in) :: value
    character(len=:), allocatable :: kind, name, place
    kind = trim(kinds(value%kind))
    select case (random_below(3))
    case (0)
      call lines(code, constant(value))
    case (1)
      name = 'v'//number_text(tables)
      tables = tables + 1
      call lines(data, 'data '//name//' '//number_text(bits(value%kind)/8)//'|constant u8 1|end_data|'// &
                 'data '//name//'x 1|zeros 3|'//constant(value)//'|end_data')
      call lines(code, 'address '//name//'x 3|load '//kind)
    case (2)
      place = number_text(random_below(1000))
      call lines(code, 'local '//place//'|'//constant(value)//'|store '//kind//'|local '//place//'|load '//kind)
    end select
  end subroutine put

  subroutine check(value, label)                     ! the value on the stack is this one
    type(number), intent(in) :: value
    character(len=*), intent(in) :: label
    checks = checks + 1
    labels(checks) = label
    call lines(code, constant(value)//'|equal '//trim(kinds(value%kind))//'|constant i32 0|equal i32|if|constant i32 '// &
               number_text(checks)//'|call failed 1|end')
  end subroutine check

  function constant(value) result(text)              ! real numbers as their bits
    type(number), intent(in) :: value
    character(len=:), allocatable :: text
    character(len=50) :: digits
    integer(long) :: n
    if (value%kind == f32) then
      n = iand(int(transfer(real(value%x, real32), 1_int32), long), 4294967295_long)
    else if (value%kind > f32) then
      n = transfer(value%x, 1_int64)
    else
      n = value%n
      if (n > huge(1_int64)) n = n - shiftl(1_long, 64)
    end if
    write (digits, '(i0)') n
    text = 'constant '//trim(kinds(value%kind))//' '//trim(digits)
  end function constant

  function random_below(limit) result(n)
    integer, intent(in) :: limit
    integer :: n
    real(real64) :: chance
    call random_number(chance)
    n = int(chance*limit)
  end function random_below

  function random_bits(count) result(n)
    integer, intent(in) :: count
    integer(long) :: n
    integer :: i
    n = 0
    do i = 1, count
      n = 2*n + random_below(2)
    end do
  end function random_bits

  function between(low, high) result(x)
    real(real64), intent(in) :: low, high
    real(real64) :: x
    call random_number(x)
    x = low + (high - low)*x
  end function between

  pure function wrapped(kind, n) result(value)
    integer, intent(in) :: kind
    integer(long), intent(in) :: n
    type(number) :: value
    value%kind = kind
    value%n = iand(n, shiftl(1_long, bits(kind)) - 1)
    if (kind <= 4 .and. btest(value%n, bits(kind) - 1)) value%n = value%n - shiftl(1_long, bits(kind))
  end function wrapped

  pure function real_number(kind, x) result(value)   ! rounded once
    integer, intent(in) :: kind
    real(real64), intent(in) :: x
    type(number) :: value
    value%kind = kind
    value%x = x
    if (kind == f32) value%x = real(x, real32)
  end function real_number

  function some(kind) result(value)
    integer, intent(in) :: kind
    type(number) :: value
    if (kind >= f32) then
      select case (random_below(6))
      case (0)
        value = real_number(kind, 0.0_real64)
      case (1)
        value = real_number(kind, 1.0_real64)
      case (2)
        value = real_number(kind, -1.5_real64)
      case (3)
        value = real_number(kind, 3.0e9_real64)
      case (4)
        value = real_number(kind, between(-100.0_real64, 100.0_real64))
      case default
        value = real_number(kind, between(-1.0e6_real64, 1.0e6_real64))
      end select
      return
    end if
    select case (random_below(10))
    case (0)
      value = wrapped(kind, 0_long)
    case (1)
      value = wrapped(kind, 1_long)
    case (2)
      value = wrapped(kind, 2_long)
    case (3)
      value = wrapped(kind, 7_long)
    case (4)
      value = wrapped(kind, -1_long)
    case (5)
      value = wrapped(kind, -2_long)
    case (6)
      value = wrapped(kind, shiftl(1_long, bits(kind) - 1))
    case (7)
      value = wrapped(kind, shiftl(1_long, bits(kind) - 1) - 1)
    case (8)
      value = wrapped(kind, random_bits(64))
    case default
      value = wrapped(kind, random_bits(5))
    end select
  end function some

  pure function result_of(operation, a, b) result(value)
    character(len=*), intent(in) :: operation
    type(number), intent(in) :: a, b
    type(number) :: value
    logical :: is_less, is_equal
    is_less = merge(a%x < b%x, a%n < b%n, a%kind >= f32)
    is_equal = merge(.not. (a%x < b%x .or. a%x > b%x), a%n == b%n, a%kind >= f32)
    select case (operation)
    case ('equal')
      value%n = merge(1, 0, is_equal)
    case ('not_equal')
      value%n = merge(0, 1, is_equal)
    case ('less')
      value%n = merge(1, 0, is_less)
    case ('less_equal')
      value%n = merge(1, 0, is_less .or. is_equal)
    case ('greater')
      value%n = merge(0, 1, is_less .or. is_equal)
    case ('greater_equal')
      value%n = merge(0, 1, is_less)
    case ('add')
      value = number(a%kind, a%n + b%n, a%x + b%x)
    case ('subtract')
      value = number(a%kind, a%n - b%n, a%x - b%x)
    case ('multiply')
      value = number(a%kind, 0, a%x*b%x)
      if (a%kind < f32) value%n = low_product(a%n, b%n)
    case ('divide')
      value%kind = a%kind
      if (a%kind >= f32) then
        value%x = a%x/b%x
      else
        value%n = a%n/b%n
      end if
    case ('remainder')
      value = number(a%kind, mod(a%n, b%n))
    case ('and')
      value = number(a%kind, iand(a%n, b%n))
    case ('or')
      value = number(a%kind, ior(a%n, b%n))
    case ('xor')
      value = number(a%kind, ieor(a%n, b%n))
    case ('shift_left')
      value = number(a%kind, shiftl(a%n, int(b%n)))
    case ('shift_right')
      value = number(a%kind, shifta(a%n, int(b%n)))
    end select
    if (value%kind >= f32) then
      value = real_number(value%kind, value%x)
    else
      value = wrapped(value%kind, value%n)
    end if
  end function result_of

  !> The lower 64 bits, without a product that 128 bits do not hold
  pure function low_product(a, b) result(n)
    integer(long), intent(in) :: a, b
    integer(long) :: n, low_a, low_b
    integer(long), parameter :: half = 4294967295_long
    low_a = iand(a, half)
    low_b = iand(b, half)
    n = low_a*low_b + shiftl(iand(iand(shifta(a, 32), half)*low_b + iand(shifta(b, 32), half)*low_a, half), 32)
  end function low_product

  subroutine write_operations()
    character(len=13), parameter :: names(16) = [character(len=13) :: 'add', 'subtract', 'multiply', 'divide', &
      'equal', 'not_equal', 'less', 'less_equal', 'greater', 'greater_equal', &
      'remainder', 'and', 'or', 'xor', 'shift_left', 'shift_right']
    integer :: round, i, kind, to
    type(number) :: a, b
    call start_program()
    do round = 1, 4
      do i = 1, size(names)
        do kind = 1, size(kinds)
          if (kind >= f32 .and. i > 10) cycle        ! not for real numbers
          a = some(kind)
          b = some(kind)
          if (random_below(5) == 0) b = a
          if (names(i) == 'divide' .or. names(i) == 'remainder') then
            ! the smallest number divided by -1 does not fit, WebAssembly stops
            if (b%n == 0 .or. (b%n == -1 .and. a%n == -shiftl(1_long, bits(kind) - 1))) b%n = 1
            if (kind >= f32 .and. .not. abs(b%x) > 0) b%x = 1
          end if
          if (names(i)(:min(5, len_trim(names(i)))) == 'shift') b%n = random_below(bits(kind))
          call put(a)
          call put(b)
          call lines(code, trim(names(i))//' '//kinds(kind))
          call check(result_of(trim(names(i)), a, b), trim(names(i))//' of '//constant(a)//' and '//constant(b))
        end do
      end do
      do kind = 1, size(kinds)
        a = some(kind)
        call put(a)
        call lines(code, 'negate '//kinds(kind))
        b = real_number(kind, -a%x)
        if (kind < f32) b = wrapped(kind, -a%n)
        call check(b, 'negate '//constant(a))
        do to = 1, size(kinds)
          call write_conversion(kind, to)
        end do
      end do
    end do
    do kind = f32, size(kinds)
      do i = 1, 8
        a = some(kind)
        a%x = abs(a%x)
        call put(a)
        call lines(code, 'square_root '//kinds(kind))
        call check(real_number(kind, sqrt(a%x)), 'square_root '//constant(a))
      end do
    end do
  end subroutine write_operations

  subroutine write_conversion(kind, to)
    integer, intent(in) :: kind, to
    type(number) :: a, r
    real(real64) :: low, high
    a = some(kind)
    if (kind >= f32 .and. to < f32) then             ! what the integer holds
      low = 0
      high = 2.0_real64**bits(to)
      if (to <= 4) low = -high/2
      if (to <= 4) high = high/2
      if (random_below(2) == 0) then
        low = 0
        high = 100
      end if
      a = real_number(kind, between(low, high*0.99_real64))
      r = number(to, int(a%x, long))
    else if (kind >= f32) then
      r = real_number(to, a%x)
    else if (to >= f32) then
      ! just above the middle of two neighbours, lost if a half is rounded
      if (kind == u64 .and. random_below(2) == 0) a%n = shiftl(1_long, 63) + shiftl(1_long, merge(39, 10, to == f32)) + 1
      r%kind = to
      r%x = nearest_real(a%n, merge(24, 53, to == f32))
    else
      r = wrapped(to, a%n)
    end if
    call put(a)
    call lines(code, 'convert '//trim(kinds(kind))//' '//kinds(to))
    call check(r, 'convert to '//trim(kinds(to))//' '//constant(a))
  end subroutine write_conversion

  !> With this many digits, a half to the even neighbour. Rounding to 53 digits first would not be exact for 24
  pure function nearest_real(n, digits) result(x)
    integer(long), intent(in) :: n
    integer, intent(in) :: digits
    real(real64) :: x
    integer(long) :: q, r
    integer :: extra
    extra = max(int(bit_size(n)) - leadz(abs(n)) - digits, 0)
    q = shiftr(abs(n), extra)
    r = 2*(abs(n) - shiftl(q, extra))
    if (r > shiftl(1_long, extra) .or. (r == shiftl(1_long, extra) .and. btest(q, 0))) q = q + 1
    x = scale(real(q, real64), extra)
    if (n < 0) x = -x
  end function nearest_real

  !> Deep expressions with calls and conditions inside
  subroutine write_expressions()
    integer :: i
    type(number) :: value
    call start_program()
    call lines(data, 'procedure difference 0|parameter 0|load i32|parameter 1|load i32|subtract i32|return i32|end_procedure')
    call lines(data, 'procedure twice 8|local 4|parameter 0|load i32|store i32|local 4|load i32|'// &
               'duplicate|add i32|return i32|end_procedure')
    do i = 1, 60
      call build(merge(10, 60, random_below(2) == 0), value)
      call check(value, 'expression '//number_text(i))
    end do
  end subroutine write_expressions

  recursive subroutine build(size, value)
    integer, intent(in) :: size
    type(number), intent(out) :: value
    character(len=8), parameter :: names(5) = [character(len=8) :: 'add', 'subtract', 'multiply', 'less', 'xor']
    type(number) :: a, b, c
    integer :: left, i
    if (size == 0) then
      value%n = random_below(2000) - 1000
      call lines(code, constant(value))
      return
    end if
    select case (random_below(8))
    case (0)                                         ! the last value is the first argument
      call build(size/2, b)
      call build(size/2, a)
      call lines(code, 'call difference 2 i32')
      value = result_of('subtract', a, b)
    case (1)
      call build(size/3, c)
      call lines(code, 'if i32')
      call build(size/3, a)
      call lines(code, 'else')
      call build(size/3, b)
      call lines(code, 'end')
      value = b
      if (c%n /= 0) value = a
    case (2)
      call build(size/2, a)
      call lines(code, 'local 0')
      call build(size/2, b)
      call lines(code, 'assign i32|local 0|load i32|add i32|add i32')
      value = result_of('add', a, result_of('add', b, b))
    case (3)
      call build(size - 1, a)
      call lines(code, 'procedure_address twice|call_address 1 i32')
      value = result_of('add', a, a)
    case default
      left = random_below(size)
      call build(left, a)
      call build(size - 1 - left, b)
      i = random_below(5) + 1
      call lines(code, trim(names(i))//' i32')
      value = result_of(trim(names(i)), a, b)
    end select
  end subroutine build

end program test_ir
